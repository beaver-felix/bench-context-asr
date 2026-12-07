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
