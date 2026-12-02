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

// ModelSpec describes one of the 12 benchmark configurations in requirement.md.
type ModelSpec struct {
	RunID        string
	Family       string // copyne | qwen3_asr | zipformer | paraformer | voxtral | doubao
	DisplayName  string
	Backend      string // "uv" or "go_doubao"
	EnvName      string // uv env name when Backend == "uv"
	RunnerScript string // relative Python runner path when Backend == "uv"
	RunnerArgs   []string
	Mode         string // wo_hotword | w_hotword | offline | online
	UsesHotwords bool
	IsStreaming  bool
}

// BenchmarkModels lists all 12 rows in the exact order of requirement.md.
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
		UsesHotwords: true,
	},
	{
		RunID:        "qwen3_asr_1_7b_wo_hotword",
		Family:       "qwen3_asr",
		DisplayName:  "Qwen3-ASR-1.7B (pre-trained w/o hotword)",
		Backend:      "uv",
		EnvName:      "qwen3_asr",
		RunnerScript: "runners/run_qwen3_asr.py",
		RunnerArgs:   []string{"--mode", "wo_hotword"},
		Mode:         "wo_hotword",
	},
	{
		RunID:        "qwen3_asr_1_7b_w_hotword",
		Family:       "qwen3_asr",
		DisplayName:  "Qwen3-ASR-1.7B (pre-trained w/ hotword)",
		Backend:      "uv",
		EnvName:      "qwen3_asr",
		RunnerScript: "runners/run_qwen3_asr.py",
		RunnerArgs:   []string{"--mode", "w_hotword"},
		Mode:         "w_hotword",
		UsesHotwords: true,
	},
	{
		RunID:        "zipformer_online_offline_mode",
		Family:       "zipformer",
		DisplayName:  "Zipformer-online-transducer (offline pre-trained)",
		Backend:      "uv",
		EnvName:      "zipformer",
		RunnerScript: "runners/run_zipformer.py",
		RunnerArgs:   []string{"--mode", "offline"},
		Mode:         "offline",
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
		RunID:        "paraformer_online_offline_mode",
		Family:       "paraformer",
		DisplayName:  "Paraformer-online-transducer (offline pre-trained)",
		Backend:      "uv",
		EnvName:      "paraformer",
		RunnerScript: "runners/run_paraformer.py",
		RunnerArgs:   []string{"--mode", "offline"},
		Mode:         "offline",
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
	{
		RunID:        "voxtral_mini_4b_offline_mode",
		Family:       "voxtral",
		DisplayName:  "Voxtral-Mini-4B-Realtime (offline pre-trained)",
		Backend:      "uv",
		EnvName:      "voxtral",
		RunnerScript: "runners/run_voxtral.py",
		RunnerArgs:   []string{"--mode", "offline"},
		Mode:         "offline",
	},
	{
		RunID:        "voxtral_mini_4b_online_mode",
		Family:       "voxtral",
		DisplayName:  "Voxtral-Mini-4B-Realtime (online pre-trained)",
		Backend:      "uv",
		EnvName:      "voxtral",
		RunnerScript: "runners/run_voxtral.py",
		RunnerArgs:   []string{"--mode", "online"},
		Mode:         "online",
		IsStreaming:  true,
	},
	{
		RunID:        "doubao_asr_wo_hotword",
		Family:       "doubao",
		DisplayName:  "Doubao-ASR (w/o hotword)",
		Backend:      "go_doubao",
		EnvName:      "native-go",
		Mode:         "wo_hotword",
		UsesHotwords: false,
	},
	{
		RunID:        "doubao_asr_w_hotword",
		Family:       "doubao",
		DisplayName:  "Doubao-ASR (w/ hotword)",
		Backend:      "go_doubao",
		EnvName:      "native-go",
		Mode:         "w_hotword",
		UsesHotwords: true,
	},
}

func FindModel(runID string) (ModelSpec, bool) {
	for _, m := range BenchmarkModels {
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
	case "qwen3_asr", "qwen3", "qwen", "qwen3_asr_1_7b":
		return "qwen3_asr", true
	case "zipformer", "zipformer_online", "zipformer_online_transducer":
		return "zipformer", true
	case "paraformer", "paraformer_online", "paraformer_online_transducer":
		return "paraformer", true
	case "voxtral", "voxtral_mini_4b", "voxtral_realtime", "voxtral_mini_4b_realtime":
		return "voxtral", true
	case "doubao", "doubao_asr":
		return "doubao", true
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
	case "offline", "offline_mode":
		return "offline", true
	case "online", "online_mode", "streaming":
		return "online", true
	default:
		return "", false
	}
}

// ResolveModels resolves explicit run_ids (--models) and/or family+option filters (--model, --option).
// Preserves BenchmarkModels ordering and deduplicates results.
func ResolveModels(runIDs, families, options []string) ([]string, error) {
	if len(runIDs) == 0 && len(families) == 0 && len(options) == 0 {
		return nil, nil
	}

	selected := make(map[string]bool)
	for _, id := range runIDs {
		spec, ok := FindModel(strings.TrimSpace(id))
		if !ok {
			return nil, fmt.Errorf("unknown model run_id %q (run `bench-asr list-models`)", id)
		}
		selected[spec.RunID] = true
	}

	if len(families) > 0 || len(options) > 0 {
		famSet := make(map[string]bool, len(families))
		for _, f := range families {
			cf, ok := canonicalFamily(f)
			if !ok {
				return nil, fmt.Errorf("unknown --model %q (valid: copyne, qwen3_asr, zipformer, paraformer, voxtral, doubao)", f)
			}
			famSet[cf] = true
		}
		optSet := make(map[string]bool, len(options))
		for _, o := range options {
			co, ok := canonicalOption(o)
			if !ok {
				return nil, fmt.Errorf("unknown --option %q (valid: wo_hotword, w_hotword, offline, online)", o)
			}
			optSet[co] = true
		}

		matched := 0
		for _, spec := range BenchmarkModels {
			if len(famSet) > 0 && !famSet[spec.Family] {
				continue
			}
			if len(optSet) > 0 && !optSet[spec.Mode] {
				continue
			}
			selected[spec.RunID] = true
			matched++
		}
		if matched == 0 {
			return nil, fmt.Errorf("no benchmark configuration matches --model=%v --option=%v (run `bench-asr list-models`)", families, options)
		}
	}

	out := make([]string, 0, len(selected))
	for _, spec := range BenchmarkModels {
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
	ASRDir              string   `json:"asr_dir"`
}

func intPtr(v int) *int           { return &v }
func floatPtr(v float64) *float64 { return &v }

func BuildSummaryRows(resultsSplitDir string) []SummaryRow {
	rows := make([]SummaryRow, 0, len(BenchmarkModels))
	for _, spec := range BenchmarkModels {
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
		}
		if hasT {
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
		"total_audio_sec", "rtf", "strict_no_tn_ne_cer", "strict_no_tn_u_cer", "asr_dir",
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
			csvFloat(r.TotalAudioSec), csvFloat(r.RTF), csvFloat(r.StrictNoTNNECER), csvFloat(r.StrictNoTNUCER), r.ASRDir,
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
	if err := os.MkdirAll(resultsSplitDir, 0o755); err != nil {
		return SummaryArtifacts{}, err
	}
	rows := BuildSummaryRows(resultsSplitDir)

	fullMD := "# Contextual & Streaming ASR Benchmark Results\n\n" +
		"## Primary Benchmark Table\n\n" +
		RenderRequirementMarkdown(rows) +
		"\n## Supplementary Diagnostics\n\n" +
		RenderDiagnosticMarkdown(rows)

	mdPath := filepath.Join(resultsSplitDir, "summary.md")
	csvPath := filepath.Join(resultsSplitDir, "summary.csv")
	jsonPath := filepath.Join(resultsSplitDir, "summary.json")

	if err := os.WriteFile(mdPath, []byte(fullMD), 0o644); err != nil {
		return SummaryArtifacts{}, err
	}
	if err := writeSummaryCSV(csvPath, rows); err != nil {
		return SummaryArtifacts{}, err
	}
	if err := iox.WriteJSON(jsonPath, rows); err != nil {
		return SummaryArtifacts{}, err
	}
	return SummaryArtifacts{
		Markdown: mdPath,
		CSV:      csvPath,
		JSON:     jsonPath,
		Rows:     rows,
	}, nil
}
