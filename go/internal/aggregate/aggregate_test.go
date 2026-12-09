package aggregate_test

import (
	"path/filepath"
	"reflect"
	"testing"

	"bench-context-asr/internal/aggregate"
	"bench-context-asr/internal/iox"
)

func TestResolveModels(t *testing.T) {
	cases := []struct {
		name     string
		runIDs   []string
		families []string
		options  []string
		want     []string
		wantErr  bool
	}{
		{
			name: "empty means all",
			want: nil,
		},
		{
			name:     "single copyne + option",
			families: []string{"copyne"},
			options:  []string{"w_hotword"},
			want:     []string{"copyne_w_hotword"},
		},
		{
			name:     "copyne family selects both full options",
			families: []string{"copyne"},
			want:     []string{"copyne_wo_hotword", "copyne_w_hotword"},
		},
		{
			name:     "aliases work",
			families: []string{"zipformer-online", "paraformer_online_transducer"},
			options:  []string{"streaming"},
			want:     []string{"zipformer_online_online_mode", "paraformer_online_online_mode"},
		},
		{
			name:    "option online selects native streaming models",
			options: []string{"online"},
			want: []string{
				"zipformer_online_online_mode",
				"paraformer_online_online_mode",
			},
		},
		{
			name:     "combine runIDs and family+option with order and dedup",
			runIDs:   []string{"paraformer_online_online_mode", "copyne_w_hotword"},
			families: []string{"copyne"},
			options:  []string{"w_hotword"},
			want:     []string{"copyne_w_hotword", "paraformer_online_online_mode"},
		},
		{
			name:     "incompatible copyne+online returns error",
			families: []string{"copyne"},
			options:  []string{"online"},
			wantErr:  true,
		},
		{
			name:     "removed non-streaming model qwen3_asr returns error",
			families: []string{"qwen3_asr"},
			wantErr:  true,
		},
		{
			name:     "removed expensive model voxtral returns error",
			families: []string{"voxtral"},
			wantErr:  true,
		},
		{
			name:     "removed api model doubao returns error",
			families: []string{"doubao"},
			wantErr:  true,
		},
		{
			name:    "removed offline option returns error",
			options: []string{"offline"},
			wantErr: true,
		},
		{
			name:    "unknown option returns error",
			options: []string{"turbo"},
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := aggregate.ResolveModels(tc.runIDs, tc.families, tc.options)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("ResolveModels(%v, %v, %v) = %v, want %v", tc.runIDs, tc.families, tc.options, got, tc.want)
			}
		})
	}
}

func TestResolveModelsDelayedSuite(t *testing.T) {
	list, err := aggregate.ModelsForSuite("delayed")
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 4 {
		t.Fatalf("expected 4 delayed configs, got %d", len(list))
	}
	gotCopyNE, err := aggregate.ResolveModelsForSuite("delayed", nil, []string{"copyne"}, []string{"w_hotword"})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(gotCopyNE, []string{"copyne_w_hotword_delayed"}) {
		t.Fatalf("unexpected delayed CopyNE match: %v", gotCopyNE)
	}
	gotOnline, err := aggregate.ResolveModelsForSuite("delayed", nil, nil, []string{"online"})
	if err != nil {
		t.Fatal(err)
	}
	wantOnline := []string{"zipformer_online_delayed", "paraformer_online_delayed"}
	if !reflect.DeepEqual(gotOnline, wantOnline) {
		t.Fatalf("unexpected delayed online match: %v != %v", gotOnline, wantOnline)
	}
}

func TestResolveModelsAblationSuite(t *testing.T) {
	list, err := aggregate.ModelsForSuite("ablation")
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 16 {
		t.Fatalf("expected 16 stride ablation configs, got %d", len(list))
	}

	gotAllW, err := aggregate.ResolveModelsFiltered("ablation", nil, []string{"copyne"}, []string{"w_hotword"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantAllW := []string{
		"copyne_w_hotword_160ms",
		"copyne_w_hotword_500ms",
		"copyne_w_hotword_2000ms",
		"copyne_w_hotword_full",
	}
	if !reflect.DeepEqual(gotAllW, wantAllW) {
		t.Fatalf("unexpected ablation w_hotword match: %v != %v", gotAllW, wantAllW)
	}

	gotZip, err := aggregate.ResolveModelsFiltered("ablation", nil, []string{"zipformer"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantZip := []string{
		"zipformer_online_160ms",
		"zipformer_online_500ms",
		"zipformer_online_2000ms",
		"zipformer_online_full",
	}
	if !reflect.DeepEqual(gotZip, wantZip) {
		t.Fatalf("unexpected ablation zipformer match: %v != %v", gotZip, wantZip)
	}

	got160, err := aggregate.ResolveModelsFiltered("ablation", nil, nil, nil, []string{"160"})
	if err != nil {
		t.Fatal(err)
	}
	want160 := []string{
		"copyne_wo_hotword_160ms",
		"copyne_w_hotword_160ms",
		"zipformer_online_160ms",
		"paraformer_online_160ms",
	}
	if !reflect.DeepEqual(got160, want160) {
		t.Fatalf("unexpected ablation 160ms match: %v != %v", got160, want160)
	}

	gotParaFull, err := aggregate.ResolveModelsFiltered("ablation", nil, []string{"paraformer"}, []string{"online"}, []string{"2s", "full"})
	if err != nil {
		t.Fatal(err)
	}
	wantParaFull := []string{
		"paraformer_online_2000ms",
		"paraformer_online_full",
	}
	if !reflect.DeepEqual(gotParaFull, wantParaFull) {
		t.Fatalf("unexpected ablation paraformer match: %v != %v", gotParaFull, wantParaFull)
	}

	if _, err := aggregate.ResolveModelsFiltered("ablation", nil, nil, nil, []string{"300ms"}); err == nil {
		t.Fatalf("expected error for unsupported stride 300ms")
	}
}

func TestBuildSummaryRowsPrefersTimingModelLabel(t *testing.T) {
	splitDir := t.TempDir()
	runDir := filepath.Join(splitDir, "copyne_w_hotword_500ms")
	wantLabel := "CopyNE (w/ hotword, immediate @ 500ms)"
	if err := iox.WriteJSON(filepath.Join(runDir, "timing.json"), iox.TimingSummary{
		Model:             wantLabel,
		NumUtterances:     5,
		TotalAudioSec:     20.0,
		ProcessingTimeSec: 1.0,
		RTF:               0.05,
	}); err != nil {
		t.Fatal(err)
	}
	rows := aggregate.BuildSummaryRowsForSuite("ablation", splitDir)
	found := false
	for _, r := range rows {
		if r.RunID == "copyne_w_hotword_500ms" {
			found = true
			if r.Model != wantLabel {
				t.Fatalf("row.Model = %q, want %q", r.Model, wantLabel)
			}
		}
	}
	if !found {
		t.Fatalf("copyne_w_hotword_500ms row not found")
	}
}
