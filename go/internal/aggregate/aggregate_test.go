package aggregate_test

import (
	"reflect"
	"testing"

	"bench-context-asr/internal/aggregate"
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
			name:     "single model + option",
			families: []string{"qwen3_asr"},
			options:  []string{"w_hotword"},
			want:     []string{"qwen3_asr_1_7b_w_hotword"},
		},
		{
			name:     "aliases work",
			families: []string{"qwen3", "doubao-asr"},
			options:  []string{"wo"},
			want:     []string{"qwen3_asr_1_7b_wo_hotword", "doubao_asr_wo_hotword"},
		},
		{
			name:     "family only selects both options",
			families: []string{"copyne"},
			want:     []string{"copyne_wo_hotword", "copyne_w_hotword"},
		},
		{
			name:    "option only selects all streaming online models",
			options: []string{"online"},
			want: []string{
				"zipformer_online_online_mode",
				"paraformer_online_online_mode",
				"voxtral_mini_4b_online_mode",
			},
		},
		{
			name:     "combine runIDs and family+option with order and dedup",
			runIDs:   []string{"voxtral_mini_4b_offline_mode", "copyne_w_hotword"},
			families: []string{"copyne"},
			options:  []string{"w_hotword"},
			want:     []string{"copyne_w_hotword", "voxtral_mini_4b_offline_mode"},
		},
		{
			name:     "incompatible model+option returns error",
			families: []string{"copyne"},
			options:  []string{"online"},
			wantErr:  true,
		},
		{
			name:     "unknown model returns error",
			families: []string{"whisper"},
			wantErr:  true,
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
