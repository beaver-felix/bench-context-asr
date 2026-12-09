package orchestrator

import (
	"path/filepath"
	"strings"
	"testing"

	"bench-context-asr/internal/aggregate"
)

func TestCanCoalesceStreamingSpec(t *testing.T) {
	ablation, err := aggregate.ModelsForSuite("ablation")
	if err != nil {
		t.Fatalf("ModelsForSuite(ablation): %v", err)
	}
	for _, spec := range ablation {
		got := canCoalesceStreamingSpec(spec)
		want := spec.Family == "zipformer" || spec.Family == "paraformer"
		if got != want {
			t.Errorf("canCoalesceStreamingSpec(%s) = %v, want %v", spec.RunID, got, want)
		}
	}

	baseline, err := aggregate.ModelsForSuite("baseline")
	if err != nil {
		t.Fatalf("ModelsForSuite(baseline): %v", err)
	}
	for _, spec := range baseline {
		if canCoalesceStreamingSpec(spec) {
			t.Errorf("canCoalesceStreamingSpec(%s) = true for baseline native spec, want false", spec.RunID)
		}
	}
}

func TestBuildMultiStrideRunnerArgs(t *testing.T) {
	ablation, err := aggregate.ModelsForSuite("ablation")
	if err != nil {
		t.Fatalf("ModelsForSuite(ablation): %v", err)
	}
	var zfGroup []aggregate.ModelSpec
	for _, spec := range ablation {
		if spec.Family == "zipformer" {
			zfGroup = append(zfGroup, spec)
		}
	}
	if len(zfGroup) != 4 {
		t.Fatalf("expected 4 zipformer ablation specs, got %d", len(zfGroup))
	}

	cfg := Config{
		RepoRoot:       "/repo",
		DatasetPath:    "/repo/data/test-ne.json",
		SherpaThreads:  2,
		SherpaProvider: "cuda",
		ZipformerQuant: "fp16",
		HoldTokens:     3,
		StableUpdates:  2,
	}
	args := buildMultiStrideRunnerArgs(zfGroup, cfg, "/out/test-ne")
	joined := strings.Join(args, " ")

	for _, want := range []string{
		"--provider cuda",
		"--quant fp16",
		"--num-threads 2",
		"--multi-stride-out 160ms=" + filepath.Join("/out/test-ne", "zipformer_online_160ms"),
		"--multi-stride-out 500ms=" + filepath.Join("/out/test-ne", "zipformer_online_500ms"),
		"--multi-stride-out 2000ms=" + filepath.Join("/out/test-ne", "zipformer_online_2000ms"),
		"--multi-stride-out full=" + filepath.Join("/out/test-ne", "zipformer_online_full"),
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("missing %q in args: %s", want, joined)
		}
	}
}

func TestOrderSpecsForRun(t *testing.T) {
	ablation, err := aggregate.ModelsForSuite("ablation")
	if err != nil {
		t.Fatalf("ModelsForSuite(ablation): %v", err)
	}
	ordered := orderSpecsForRun(ablation)
	if len(ordered) != 16 {
		t.Fatalf("expected 16 specs, got %d", len(ordered))
	}
	// Expect copyne (0..7) >> paraformer (8..11) >> zipformer (12..15)
	for i := 0; i < 8; i++ {
		if ordered[i].Family != "copyne" {
			t.Fatalf("ordered[%d].Family = %s, want copyne", i, ordered[i].Family)
		}
	}
	for i := 8; i < 12; i++ {
		if ordered[i].Family != "paraformer" {
			t.Fatalf("ordered[%d].Family = %s, want paraformer", i, ordered[i].Family)
		}
	}
	for i := 12; i < 16; i++ {
		if ordered[i].Family != "zipformer" {
			t.Fatalf("ordered[%d].Family = %s, want zipformer", i, ordered[i].Family)
		}
	}
}

func TestNormalizeCopyNEDelayPolicy(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{"", "", false},
		{"default", "", false},
		{"immediate", "immediate", false},
		{"IMMEDIATE", "immediate", false},
		{"stability_holdback", "stability_holdback", false},
		{"none", "none", false},
		{"bogus", "", true},
	}
	for _, tc := range cases {
		got, err := NormalizeCopyNEDelayPolicy(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Errorf("NormalizeCopyNEDelayPolicy(%q): expected error, got %q", tc.in, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("NormalizeCopyNEDelayPolicy(%q): unexpected error: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("NormalizeCopyNEDelayPolicy(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestBuildPythonRunnerArgsCopyNEDelayPolicy(t *testing.T) {
	// 1. Ablation + immediate: chunked CopyNE overrides to immediate without hold/stable flags; full stays full.
	spec500, ok := aggregate.FindModelInSuite("ablation", "copyne_w_hotword_500ms")
	if !ok {
		t.Fatal("missing copyne_w_hotword_500ms")
	}
	specFull, ok := aggregate.FindModelInSuite("ablation", "copyne_w_hotword_full")
	if !ok {
		t.Fatal("missing copyne_w_hotword_full")
	}
	specZip, ok := aggregate.FindModelInSuite("ablation", "zipformer_online_500ms")
	if !ok {
		t.Fatal("missing zipformer_online_500ms")
	}

	cfgImmAbl := Config{
		RepoRoot:          "/repo",
		Suite:             "ablation",
		DatasetPath:       "/repo/data/test-ne.json",
		CopyNEDelayPolicy: "immediate",
		ChunkMs:           2000.0,
		HoldTokens:        3,
		StableUpdates:     2,
	}
	args500 := strings.Join(buildPythonRunnerArgs(spec500, cfgImmAbl, "/out/r"), " ")
	if !strings.Contains(args500, "--delay-policy immediate --chunk-ms 500") {
		t.Errorf("ablation 500ms + immediate got: %s", args500)
	}
	if strings.Contains(args500, "--hold-tokens") || strings.Contains(args500, "--stable-updates") {
		t.Errorf("immediate should not pass hold/stable flags: %s", args500)
	}

	argsFull := strings.Join(buildPythonRunnerArgs(specFull, cfgImmAbl, "/out/r"), " ")
	if strings.Contains(argsFull, "--delay-policy") {
		t.Errorf("ablation full should stay full-utterance even with immediate override: %s", argsFull)
	}

	argsZip := strings.Join(buildPythonRunnerArgs(specZip, cfgImmAbl, "/out/r"), " ")
	if !strings.Contains(argsZip, "--delay-policy stability_holdback --chunk-ms 500 --hold-tokens 3 --stable-updates 2") {
		t.Errorf("copyne policy override must not alter zipformer: %s", argsZip)
	}

	// 2. Baseline + immediate: enables immediate streaming on CopyNE @ cfg.ChunkMs (160ms).
	specBase, ok := aggregate.FindModelInSuite("baseline", "copyne_wo_hotword")
	if !ok {
		t.Fatal("missing copyne_wo_hotword")
	}
	cfgImmBase := Config{
		RepoRoot:          "/repo",
		Suite:             "baseline",
		DatasetPath:       "/repo/data/test-ne.json",
		CopyNEDelayPolicy: "immediate",
		ChunkMs:           160.0,
	}
	argsBase := strings.Join(buildPythonRunnerArgs(specBase, cfgImmBase, "/out/r"), " ")
	if !strings.Contains(argsBase, "--delay-policy immediate --chunk-ms 160") {
		t.Errorf("baseline + immediate got: %s", argsBase)
	}

	// 3. Delayed + default preserves stability_holdback; delayed + none disables delay policy.
	specDel, ok := aggregate.FindModelInSuite("delayed", "copyne_w_hotword_delayed")
	if !ok {
		t.Fatal("missing copyne_w_hotword_delayed")
	}
	cfgDefDel := Config{
		RepoRoot:      "/repo",
		Suite:         "delayed",
		DatasetPath:   "/repo/data/test-ne.json",
		ChunkMs:       2000.0,
		HoldTokens:    3,
		StableUpdates: 2,
	}
	argsDelDef := strings.Join(buildPythonRunnerArgs(specDel, cfgDefDel, "/out/r"), " ")
	if !strings.Contains(argsDelDef, "--delay-policy stability_holdback --chunk-ms 2000 --hold-tokens 3 --stable-updates 2") {
		t.Errorf("delayed + default got: %s", argsDelDef)
	}

	cfgNoneDel := cfgDefDel
	cfgNoneDel.CopyNEDelayPolicy = "none"
	argsDelNone := strings.Join(buildPythonRunnerArgs(specDel, cfgNoneDel, "/out/r"), " ")
	if strings.Contains(argsDelNone, "--delay-policy") {
		t.Errorf("delayed + none should omit --delay-policy: %s", argsDelNone)
	}
}
