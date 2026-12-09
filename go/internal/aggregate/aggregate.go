package aggregate

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/metrics"
)

// ModelSpec describes one benchmark configuration (baseline, delayed, or CopyNE stride ablation).
type ModelSpec struct {
	RunID        string
	Family       string // copyne | zipformer | paraformer
	DisplayName  string
	Backend      string // "uv"
	EnvName      string // uv env name when Backend == "uv"
	RunnerScript string // relative Python runner path when Backend == "uv"
	RunnerArgs   []string
	Mode         string  // wo_hotword | w_hotword | online
	DelayPolicy  string  // "" (baseline/full) | "stability_holdback"
	Stride       string  // "" | "160ms" | "500ms" | "2000ms" | "full"
	FixedChunkMs float64 // if > 0, overrides --chunk-ms for fixed-stride ablation configs
	UsesHotwords bool
	IsStreaming  bool
}

// BenchmarkModels lists all 4 baseline configurations (CopyNE full + native streaming models).
var BenchmarkModels = []ModelSpec{
	{
		RunID:        "copyne_wo_hotword",
		Family:       "copyne",
		DisplayName:  "CopyNE (pre-trained w/o hotword)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
		Stride:       "full",
	},
	{
		RunID:        "copyne_w_hotword",
		Family:       "copyne",
		DisplayName:  "CopyNE (pre-trained w/ hotword)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		Stride:       "full",
		UsesHotwords: true,
	},
	{
		RunID:        "zipformer_online_online_mode",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (online pre-trained)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		IsStreaming:  true,
	},
	{
		RunID:        "paraformer_online_online_mode",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (online pre-trained)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		IsStreaming:  true,
	},
}

// DelayedBenchmarkModels lists all 4 generalized delayed configurations (Stability S=2 + Holdback H=3 @ 2000ms).
var DelayedBenchmarkModels = []ModelSpec{
	{
		RunID:        "copyne_wo_hotword_delayed",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/o hotword, S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
	},
	{
		RunID:        "copyne_w_hotword_delayed",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/ hotword, S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		UsesHotwords: true,
	},
	{
		RunID:        "zipformer_online_delayed",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		IsStreaming:  true,
	},
	{
		RunID:        "paraformer_online_delayed",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		IsStreaming:  true,
	},
}

// AblationBenchmarkModels lists all 16 stride ablation configs across CopyNE, Zipformer, and Paraformer
// (160ms, 500ms, 2000ms with Stability S=2 + Holdback H=3, plus full utterance flush).
var AblationBenchmarkModels = []ModelSpec{
	{
		RunID:        "copyne_wo_hotword_160ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/o hotword, S2+H3 @ 160ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "160ms",
		FixedChunkMs: 160.0,
	},
	{
		RunID:        "copyne_wo_hotword_500ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/o hotword, S2+H3 @ 500ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "500ms",
		FixedChunkMs: 500.0,
	},
	{
		RunID:        "copyne_wo_hotword_2000ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/o hotword, S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		FixedChunkMs: 2000.0,
	},
	{
		RunID:        "copyne_wo_hotword_full",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/o hotword, full)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "wo_hotword", "--emit-trace"},
		Mode:         "wo_hotword",
		Stride:       "full",
	},
	{
		RunID:        "copyne_w_hotword_160ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/ hotword, S2+H3 @ 160ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "160ms",
		FixedChunkMs: 160.0,
		UsesHotwords: true,
	},
	{
		RunID:        "copyne_w_hotword_500ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/ hotword, S2+H3 @ 500ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "500ms",
		FixedChunkMs: 500.0,
		UsesHotwords: true,
	},
	{
		RunID:        "copyne_w_hotword_2000ms",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/ hotword, S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		FixedChunkMs: 2000.0,
		UsesHotwords: true,
	},
	{
		RunID:        "copyne_w_hotword_full",
		Family:       "copyne",
		DisplayName:  "CopyNE (w/ hotword, full)",
		Backend:      "uv",
		EnvName:      "copyne",
		RunnerScript: "runners/run_copyne.py",
		RunnerArgs:   []string{"--mode", "w_hotword", "--emit-trace"},
		Mode:         "w_hotword",
		Stride:       "full",
		UsesHotwords: true,
	},
	{
		RunID:        "zipformer_online_160ms",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (S2+H3 @ 160ms)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "160ms",
		FixedChunkMs: 160.0,
		IsStreaming:  true,
	},
	{
		RunID:        "zipformer_online_500ms",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (S2+H3 @ 500ms)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "500ms",
		FixedChunkMs: 500.0,
		IsStreaming:  true,
	},
	{
		RunID:        "zipformer_online_2000ms",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		FixedChunkMs: 2000.0,
		IsStreaming:  true,
	},
	{
		RunID:        "zipformer_online_full",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (full)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "online", "--delay-policy", "full"},
		Mode:         "online",
		Stride:       "full",
	},
	{
		RunID:        "paraformer_online_160ms",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (S2+H3 @ 160ms)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "160ms",
		FixedChunkMs: 160.0,
		IsStreaming:  true,
	},
	{
		RunID:        "paraformer_online_500ms",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (S2+H3 @ 500ms)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "500ms",
		FixedChunkMs: 500.0,
		IsStreaming:  true,
	},
	{
		RunID:        "paraformer_online_2000ms",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (S2+H3 @ 2000ms)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		DelayPolicy:  "stability_holdback",
		Stride:       "2000ms",
		FixedChunkMs: 2000.0,
		IsStreaming:  true,
	},
	{
		RunID:        "paraformer_online_full",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (full)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "online", "--delay-policy", "full"},
		Mode:         "online",
		Stride:       "full",
	},
}

func IsDelaySuite(suite string) bool {
	s := strings.ToLower(strings.TrimSpace(suite))
	return s == "delayed" || s == "ablation" || s == "copyne_ablation" || s == "stride_ablation"
}

func ModelsForSuite(suite string) ([]ModelSpec, error) {
	switch strings.ToLower(strings.TrimSpace(suite)) {
	case "", "baseline":
		return BenchmarkModels, nil
	case "delayed":
		return DelayedBenchmarkModels, nil
	case "ablation", "copyne_ablation", "stride_ablation":
		return AblationBenchmarkModels, nil
	default:
		return nil, fmt.Errorf("unknown suite %q (valid: baseline, delayed, ablation)", suite)
	}
}

func FindModel(runID string) (ModelSpec, bool) {
	for _, s := range []string{"baseline", "delayed", "ablation"} {
		if m, ok := FindModelInSuite(s, runID); ok {
			return m, true
		}
	}
	return ModelSpec{}, false
}

func FindModelInSuite(suite, runID string) (ModelSpec, bool) {
	list, err := ModelsForSuite(suite)
	if err != nil {
		return ModelSpec{}, false
	}
	for _, m := range list {
		if m.RunID == runID {
			return m, true
		}
	}
	return ModelSpec{}, false
}

func normalizeKey(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = strings.NewReplacer("-", "_", " ", "_", "/", "_").Replace(s)
	return s
}

func canonicalFamily(raw string) (string, bool) {
	switch normalizeKey(raw) {
	case "copyne":
		return "copyne", true
	case "zipformer", "zipformer_online", "zipformer_online_transducer":
		return "zipformer", true
	case "paraformer", "paraformer_online", "paraformer_online_transducer":
		return "paraformer", true
	default:
		return "", false
	}
}

func canonicalOption(raw string) (string, bool) {
	switch normalizeKey(raw) {
	case "wo_hotword", "wo", "no_hotword", "without_hotword":
		return "wo_hotword", true
	case "w_hotword", "w", "hotword", "with_hotword":
		return "w_hotword", true
	case "online", "online_mode", "streaming":
		return "online", true
	default:
		return "", false
	}
}

func canonicalStride(raw string) (string, bool) {
	switch normalizeKey(raw) {
	case "160", "160ms":
		return "160ms", true
	case "500", "500ms":
		return "500ms", true
	case "2000", "2000ms", "2s":
		return "2000ms", true
	case "full", "full_utt", "utterance":
		return "full", true
	default:
		return "", false
	}
}

// ResolveModels resolves explicit run_ids (--models) and/or family+option filters (--model, --option)
// against the baseline suite.
func ResolveModels(runIDs, families, options []string) ([]string, error) {
	return ResolveModelsFiltered("baseline", runIDs, families, options, nil)
}

// ResolveModelsForSuite resolves filters against a suite ("baseline", "delayed", or "ablation").
func ResolveModelsForSuite(suite string, runIDs, families, options []string) ([]string, error) {
	return ResolveModelsFiltered(suite, runIDs, families, options, nil)
}

// ResolveModelsFiltered resolves explicit run_ids and/or family, option, and stride filters.
func ResolveModelsFiltered(suite string, runIDs, families, options, strides []string) ([]string, error) {
	catalog, err := ModelsForSuite(suite)
	if err != nil {
		return nil, err
	}
	if len(runIDs) == 0 && len(families) == 0 && len(options) == 0 && len(strides) == 0 {
		return nil, nil
	}

	selected := make(map[string]bool)
	for _, id := range runIDs {
		spec, ok := FindModelInSuite(suite, strings.TrimSpace(id))
		if !ok {
			return nil, fmt.Errorf("unknown model run_id %q for suite %q (run `bench-asr list-models --suite %s`)", id, suite, suite)
		}
		selected[spec.RunID] = true
	}

	if len(families) > 0 || len(options) > 0 || len(strides) > 0 {
		famSet := make(map[string]bool, len(families))
		for _, f := range families {
			cf, ok := canonicalFamily(f)
			if !ok {
				return nil, fmt.Errorf("unknown --model %q (valid: copyne, zipformer, paraformer)", f)
			}
			famSet[cf] = true
		}
		optSet := make(map[string]bool, len(options))
		for _, o := range options {
			co, ok := canonicalOption(o)
			if !ok {
				return nil, fmt.Errorf("unknown --option %q (valid: wo_hotword, w_hotword, online)", o)
			}
			optSet[co] = true
		}
		strideSet := make(map[string]bool, len(strides))
		for _, st := range strides {
			cs, ok := canonicalStride(st)
			if !ok {
				return nil, fmt.Errorf("unknown --stride %q (valid: 160ms, 500ms, 2000ms, full)", st)
			}
			strideSet[cs] = true
		}

		matched := 0
		for _, spec := range catalog {
			if len(famSet) > 0 && !famSet[spec.Family] {
				continue
			}
			if len(optSet) > 0 && !optSet[spec.Mode] {
				continue
			}
			if len(strideSet) > 0 && !strideSet[spec.Stride] {
				continue
			}
			selected[spec.RunID] = true
			matched++
		}
		if matched == 0 {
			return nil, fmt.Errorf("no %s configuration matches --model=%v --option=%v --stride=%v (run `bench-asr list-models --suite %s`)", suite, families, options, strides, suite)
		}
	}

	out := make([]string, 0, len(selected))
	for _, spec := range catalog {
		if selected[spec.RunID] {
			out = append(out, spec.RunID)
		}
	}
	return out, nil
}

type SummaryRow struct {
	RunID               string   `json:"run_id"`
	Model               string   `json:"model"`
	Status              string   `json:"status"`
	EvaluatedUtterances *int     `json:"evaluated_utterances"`
	CER                 *float64 `json:"cer"`
	WER                 *float64 `json:"wer"`
	NECER               *float64 `json:"ne_cer"`
	NEWER               *float64 `json:"ne_wer"`
	UCER                *float64 `json:"u_cer"`
	UWER                *float64 `json:"u_wer"`
	NES                 *int     `json:"ne_s"`
	US                  *int     `json:"u_s"`
	NED                 *int     `json:"ne_d"`
	UD                  *int     `json:"u_d"`
	NEI                 *int     `json:"ne_i"`
	UI                  *int     `json:"u_i"`
	NEN                 *int     `json:"ne_n"`
	UN                  *int     `json:"u_n"`
	NERecall            *float64 `json:"ne_recall"`
	DelayMs             *float64 `json:"delay_ms"`
	AlgoDelayMs         *float64 `json:"algo_delay_ms"`
	ComputeTailDelayMs  *float64 `json:"compute_tail_delay_ms"`
	FirstTokenDelayMs   *float64 `json:"first_token_delay_ms"`
	P95DelayMs          *float64 `json:"p95_delay_ms"`
	ProcessingTimeSec   *float64 `json:"processing_time_sec"`
	TotalAudioSec       *float64 `json:"total_audio_sec"`
	RTF                 *float64 `json:"rtf"`
	StrictNoTNNECER     *float64 `json:"strict_no_tn_ne_cer"`
	StrictNoTNUCER      *float64 `json:"strict_no_tn_u_cer"`
	AlgoCommitLagMeanMs *float64 `json:"algo_commit_lag_mean_ms,omitempty"`
	AlgoCommitLagP50Ms  *float64 `json:"algo_commit_lag_p50_ms,omitempty"`
	AlgoCommitLagP95Ms  *float64 `json:"algo_commit_lag_p95_ms,omitempty"`
	E2ECommitLagMeanMs  *float64 `json:"e2e_commit_lag_mean_ms,omitempty"`
	E2ECommitLagP50Ms   *float64 `json:"e2e_commit_lag_p50_ms,omitempty"`
	E2ECommitLagP95Ms   *float64 `json:"e2e_commit_lag_p95_ms,omitempty"`
	AlignedChars        *int     `json:"aligned_chars,omitempty"`
	MeanRevisions       *float64 `json:"mean_revisions,omitempty"`
	UncommittedFlushPct *float64 `json:"uncommitted_flush_pct,omitempty"`
	SpuriousNEAudioPct  *float64 `json:"spurious_ne_audio_pct,omitempty"`
	ASRDir              string   `json:"asr_dir"`
}

func intPtr(v int) *int           { return &v }
func floatPtr(v float64) *float64 { return &v }

func BuildSummaryRows(resultsSplitDir string) []SummaryRow {
	return BuildSummaryRowsForSuite("baseline", resultsSplitDir)
}

func BuildSummaryRowsForSuite(suite, resultsSplitDir string) []SummaryRow {
	catalog, err := ModelsForSuite(suite)
	if err != nil {
		catalog = BenchmarkModels
	}
	rows := make([]SummaryRow, 0, len(catalog))
	for _, spec := range catalog {
		runDir := filepath.Join(resultsSplitDir, spec.RunID)
		var m metrics.EvalResult
		var t iox.TimingSummary
		hasM := iox.ReadJSON(filepath.Join(runDir, "metrics.json"), &m) == nil
		hasT := iox.ReadJSON(filepath.Join(runDir, "timing.json"), &t) == nil

		status := "pending"
		if hasM && hasT {
			status = "done"
		} else if hasM || hasT {
			status = "partial"
		}

		asrDir := "-"
		if st, err := os.Stat(filepath.Join(runDir, "pred.asr")); err == nil && !st.IsDir() {
			asrDir = runDir
		}

		row := SummaryRow{
			RunID:  spec.RunID,
			Model:  spec.DisplayName,
			Status: status,
			ASRDir: asrDir,
		}
		if hasM {
			row.EvaluatedUtterances = intPtr(m.EvaluatedUtterances)
			row.CER = floatPtr(m.CER)
			row.WER = m.WER
			row.NECER = floatPtr(m.NECER)
			row.NEWER = m.NEWER
			row.UCER = floatPtr(m.UCER)
			row.UWER = m.UWER
			row.NES = intPtr(m.NES)
			row.US = intPtr(m.US)
			row.NED = intPtr(m.NED)
			row.UD = intPtr(m.UD)
			row.NEI = intPtr(m.NEI)
			row.UI = intPtr(m.UI)
			row.NEN = intPtr(m.NEN)
			row.UN = intPtr(m.UN)
			row.NERecall = floatPtr(m.NERecall)
			if m.StrictNoTN != nil {
				row.StrictNoTNNECER = floatPtr(m.StrictNoTN.NECER)
				row.StrictNoTNUCER = floatPtr(m.StrictNoTN.UCER)
			}
			if m.Delay != nil {
				row.AlgoCommitLagMeanMs = m.Delay.AlgoCommitLagMeanMs
				row.AlgoCommitLagP50Ms = m.Delay.AlgoCommitLagP50Ms
				row.AlgoCommitLagP95Ms = m.Delay.AlgoCommitLagP95Ms
				row.E2ECommitLagMeanMs = m.Delay.E2ECommitLagMeanMs
				row.E2ECommitLagP50Ms = m.Delay.E2ECommitLagP50Ms
				row.E2ECommitLagP95Ms = m.Delay.E2ECommitLagP95Ms
				row.AlignedChars = intPtr(m.Delay.AlignedChars)
				row.MeanRevisions = floatPtr(m.Delay.MeanRevisions)
				row.UncommittedFlushPct = floatPtr(m.Delay.UncommittedFlushPct)
				row.SpuriousNEAudioPct = floatPtr(m.Delay.SpuriousNEAudioPct)
			}
		}
		if hasT {
			if mLabel := strings.TrimSpace(t.Model); mLabel != "" {
				row.Model = mLabel
			}
			row.DelayMs = t.DelayMs
			row.AlgoDelayMs = t.AlgoDelayMs
			row.ComputeTailDelayMs = t.ComputeTailDelayMs
			row.FirstTokenDelayMs = t.FirstTokenDelayMs
			row.P95DelayMs = t.P95DelayMs
			row.ProcessingTimeSec = floatPtr(t.ProcessingTimeSec)
			row.TotalAudioSec = floatPtr(t.TotalAudioSec)
			row.RTF = floatPtr(t.RTF)
		}
		rows = append(rows, row)
	}
	return rows
}

func fmtPct(v *float64) string {
	if v == nil {
		return "-"
	}
	return fmt.Sprintf("%.2f%%", *v)
}

func fmtNum(v *float64, digits int) string {
	if v == nil {
		return "-"
	}
	return fmt.Sprintf("%.*f", digits, *v)
}

func fmtPairPct(a, b *float64) string {
	if a == nil && b == nil {
		return "-"
	}
	return fmt.Sprintf("%s \\| %s", fmtPct(a), fmtPct(b))
}

func fmtPairInt(a, b *int) string {
	if a == nil && b == nil {
		return "-"
	}
	sa, sb := "-", "-"
	if a != nil {
		sa = strconv.Itoa(*a)
	}
	if b != nil {
		sb = strconv.Itoa(*b)
	}
	return fmt.Sprintf("%s \\| %s", sa, sb)
}

// RenderRequirementMarkdown renders the exact Markdown table header requested in requirement.md.
func RenderRequirementMarkdown(rows []SummaryRow) string {
	var sb strings.Builder
	sb.WriteString("| model | NE-CER \\| NE-WER | U-CER \\| U-WER | NE-S \\| U-S | NE-D \\| U-D | NE-I \\| U-I | NE-N \\| U-N | NE-Recall | Delay (ms) | Processing time (s) | RTF | .asr dir |\n")
	sb.WriteString("| ----- | --------------- | ------------- | ---------- | ---------- | ---------- | ---------- | --------- | ---------- | ------------------- | --- | -------- |\n")
	for _, r := range rows {
		fmt.Fprintf(&sb, "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
			r.Model,
			fmtPairPct(r.NECER, r.NEWER),
			fmtPairPct(r.UCER, r.UWER),
			fmtPairInt(r.NES, r.US),
			fmtPairInt(r.NED, r.UD),
			fmtPairInt(r.NEI, r.UI),
			fmtPairInt(r.NEN, r.UN),
			fmtPct(r.NERecall),
			fmtNum(r.DelayMs, 1),
			fmtNum(r.ProcessingTimeSec, 2),
			fmtNum(r.RTF, 4),
			r.ASRDir,
		)
	}
	return sb.String()
}

func RenderDiagnosticMarkdown(rows []SummaryRow) string {
	var sb strings.Builder
	sb.WriteString("| model | Utts | Overall CER | Overall WER | Algo Delay (ms) | Tail Compute (ms) | TTFT (ms) | p95 Delay (ms) | Strict No-TN NE-CER | Strict No-TN U-CER |\n")
	sb.WriteString("| ----- | ---- | ----------- | ----------- | --------------- | ----------------- | --------- | -------------- | ------------------- | ------------------ |\n")
	for _, r := range rows {
		utts := "-"
		if r.EvaluatedUtterances != nil {
			utts = strconv.Itoa(*r.EvaluatedUtterances)
		}
		fmt.Fprintf(&sb, "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
			r.Model,
			utts,
			fmtPct(r.CER),
			fmtPct(r.WER),
			fmtNum(r.AlgoDelayMs, 1),
			fmtNum(r.ComputeTailDelayMs, 1),
			fmtNum(r.FirstTokenDelayMs, 1),
			fmtNum(r.P95DelayMs, 1),
			fmtPct(r.StrictNoTNNECER),
			fmtPct(r.StrictNoTNUCER),
		)
	}
	return sb.String()
}

func fmtTripleMs(a, b, c *float64) string {
	if a == nil && b == nil && c == nil {
		return "-"
	}
	return fmt.Sprintf("%s / %s / %s", fmtNum(a, 1), fmtNum(b, 1), fmtNum(c, 1))
}

// RenderDelayLagMarkdown renders commit-lag (algorithmic & end-to-end) and stability diagnostics.
func RenderDelayLagMarkdown(rows []SummaryRow) string {
	var sb strings.Builder
	sb.WriteString("| model | Algo-Lag mean / p50 / p95 (ms) | E2E-Lag mean / p50 / p95 (ms) | Aligned Chars | Revisions/utt | Final-Flush % | Spurious NE % |\n")
	sb.WriteString("| ----- | ------------------------------ | ----------------------------- | ------------- | ------------- | ------------- | ------------- |\n")
	for _, r := range rows {
		aligned := "-"
		if r.AlignedChars != nil {
			aligned = strconv.Itoa(*r.AlignedChars)
		}
		fmt.Fprintf(&sb, "| %s | %s | %s | %s | %s | %s | %s |\n",
			r.Model,
			fmtTripleMs(r.AlgoCommitLagMeanMs, r.AlgoCommitLagP50Ms, r.AlgoCommitLagP95Ms),
			fmtTripleMs(r.E2ECommitLagMeanMs, r.E2ECommitLagP50Ms, r.E2ECommitLagP95Ms),
			aligned,
			fmtNum(r.MeanRevisions, 2),
			fmtPct(r.UncommittedFlushPct),
			fmtPct(r.SpuriousNEAudioPct),
		)
	}
	return sb.String()
}

func csvFloat(v *float64) string {
	if v == nil {
		return ""
	}
	return strconv.FormatFloat(*v, 'f', -1, 64)
}

func csvInt(v *int) string {
	if v == nil {
		return ""
	}
	return strconv.Itoa(*v)
}

func writeSummaryCSV(path string, rows []SummaryRow) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	header := []string{
		"run_id", "model", "status", "evaluated_utterances",
		"cer", "wer", "ne_cer", "ne_wer", "u_cer", "u_wer",
		"ne_s", "u_s", "ne_d", "u_d", "ne_i", "u_i", "ne_n", "u_n",
		"ne_recall", "delay_ms", "algo_delay_ms", "compute_tail_delay_ms",
		"first_token_delay_ms", "p95_delay_ms", "processing_time_sec",
		"total_audio_sec", "rtf", "strict_no_tn_ne_cer", "strict_no_tn_u_cer",
		"algo_commit_lag_mean_ms", "algo_commit_lag_p50_ms", "algo_commit_lag_p95_ms",
		"e2e_commit_lag_mean_ms", "e2e_commit_lag_p50_ms", "e2e_commit_lag_p95_ms",
		"aligned_chars", "mean_revisions", "uncommitted_flush_pct", "spurious_ne_audio_pct",
		"asr_dir",
	}
	if err := w.Write(header); err != nil {
		return err
	}
	for _, r := range rows {
		rec := []string{
			r.RunID, r.Model, r.Status, csvInt(r.EvaluatedUtterances),
			csvFloat(r.CER), csvFloat(r.WER), csvFloat(r.NECER), csvFloat(r.NEWER), csvFloat(r.UCER), csvFloat(r.UWER),
			csvInt(r.NES), csvInt(r.US), csvInt(r.NED), csvInt(r.UD), csvInt(r.NEI), csvInt(r.UI), csvInt(r.NEN), csvInt(r.UN),
			csvFloat(r.NERecall), csvFloat(r.DelayMs), csvFloat(r.AlgoDelayMs), csvFloat(r.ComputeTailDelayMs),
			csvFloat(r.FirstTokenDelayMs), csvFloat(r.P95DelayMs), csvFloat(r.ProcessingTimeSec),
			csvFloat(r.TotalAudioSec), csvFloat(r.RTF), csvFloat(r.StrictNoTNNECER), csvFloat(r.StrictNoTNUCER),
			csvFloat(r.AlgoCommitLagMeanMs), csvFloat(r.AlgoCommitLagP50Ms), csvFloat(r.AlgoCommitLagP95Ms),
			csvFloat(r.E2ECommitLagMeanMs), csvFloat(r.E2ECommitLagP50Ms), csvFloat(r.E2ECommitLagP95Ms),
			csvInt(r.AlignedChars), csvFloat(r.MeanRevisions), csvFloat(r.UncommittedFlushPct), csvFloat(r.SpuriousNEAudioPct),
			r.ASRDir,
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

type SummaryArtifacts struct {
	Markdown string
	CSV      string
	JSON     string
	Rows     []SummaryRow
}

func SaveSummaryArtifacts(resultsSplitDir string) (SummaryArtifacts, error) {
	return SaveSummaryArtifactsForSuite("baseline", resultsSplitDir)
}

func SaveSummaryArtifactsForSuite(suite, resultsSplitDir string) (SummaryArtifacts, error) {
	if err := os.MkdirAll(resultsSplitDir, 0o755); err != nil {
		return SummaryArtifacts{}, err
	}
	rows := BuildSummaryRowsForSuite(suite, resultsSplitDir)

	hasDelay := IsDelaySuite(suite)
	if !hasDelay {
		for _, r := range rows {
			if r.AlgoCommitLagMeanMs != nil || r.MeanRevisions != nil {
				hasDelay = true
				break
			}
		}
	}

	title := "# Streaming & CopyNE ASR Benchmark Results\n\n"
	switch strings.ToLower(strings.TrimSpace(suite)) {
	case "delayed":
		title = "# Generalized Delayed Streaming ASR Benchmark Results (Stability S=2 + Holdback H=3 @ 2000ms)\n\n"
	case "ablation", "copyne_ablation", "stride_ablation":
		title = "# Stride Ablation Results (CopyNE / Zipformer / Paraformer @ 160ms, 500ms, 2000ms, full)\n\n"
	}
	fullMD := title +
		"## Primary Benchmark Table\n\n" +
		RenderRequirementMarkdown(rows)
	if hasDelay {
		fullMD += "\n## Commit-Lag & Stability Diagnostics\n\n" +
			RenderDelayLagMarkdown(rows)
	}
	fullMD += "\n## Supplementary Diagnostics\n\n" +
		RenderDiagnosticMarkdown(rows)

	mdPath := filepath.Join(resultsSplitDir, "summary.md")
	csvPath := filepath.Join(resultsSplitDir, "summary.csv")
	jsonPath := filepath.Join(resultsSplitDir, "summary.json")
	pidSuffix := fmt.Sprintf(".%d.tmp", os.Getpid())

	mdTmp := mdPath + pidSuffix
	if err := os.WriteFile(mdTmp, []byte(fullMD), 0o644); err != nil {
		return SummaryArtifacts{}, err
	}
	if err := os.Rename(mdTmp, mdPath); err != nil {
		return SummaryArtifacts{}, err
	}

	csvTmp := csvPath + pidSuffix
	if err := writeSummaryCSV(csvTmp, rows); err != nil {
		return SummaryArtifacts{}, err
	}
	if err := os.Rename(csvTmp, csvPath); err != nil {
		return SummaryArtifacts{}, err
	}

	jsonTmp := jsonPath + pidSuffix
	if err := iox.WriteJSON(jsonTmp, rows); err != nil {
		return SummaryArtifacts{}, err
	}
	if err := os.Rename(jsonTmp, jsonPath); err != nil {
		return SummaryArtifacts{}, err
	}
	return SummaryArtifacts{
		Markdown: mdPath,
		CSV:      csvPath,
		JSON:     jsonPath,
		Rows:     rows,
	}, nil
}
