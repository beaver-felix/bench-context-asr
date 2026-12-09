package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"bench-context-asr/internal/aggregate"
	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/metrics"
)

// DeadlineExitCode matches Python runners' EX_TEMPFAIL exit code for clean 11.5h Kaggle session cutoff.
const DeadlineExitCode = 75

// ErrDeadlineReached signals that inference stopped cleanly at the configured wall-clock deadline.
var ErrDeadlineReached = errors.New("wall-clock deadline reached; resumable state saved")

type Config struct {
	RepoRoot         string
	Suite            string // "baseline" (default) | "delayed" | "ablation"
	DatasetPath      string
	NEVocabPath      string
	TimestampsPath   string
	WavRoot          string
	ResultsRoot      string
	ModelIDs         []string // empty => all models in suite
	SkipInference    bool
	ContinueOnError  bool
	MaxSamples       int
	NoResume         bool
	NormalizeNumbers bool
	CaseSensitive    bool
	MinNELen         int

	// Per-model, T4 runtime & delayed-policy tuning flags
	CopyNECheckpoint  string
	CopyNEBatchSize   int
	CopyNEPrecision   string // auto | fp16 | fp32
	CopyNECPUThreads  int
	CopyNEFbankCache  string
	CopyNEDelayPolicy string // "" | "default" | "stability_holdback" | "immediate" | "none"
	SherpaThreads     int
	SherpaProvider   string // auto | cuda | cpu
	ChunkMs          float64
	HoldTokens       int
	StableUpdates    int
	ZipformerQuant   string // auto | fp16 | int8
	ParaformerQuant  string // auto | fp32 | int8
	DeadlineEpoch    float64
}

func findVenvNvidiaLibDirs(envDir string) []string {
	pattern := filepath.Join(envDir, ".venv", "lib", "python*", "site-packages", "nvidia", "*", "lib")
	matches, err := filepath.Glob(pattern)
	if err != nil || len(matches) == 0 {
		return nil
	}
	var dirs []string
	for _, m := range matches {
		if st, err := os.Stat(m); err == nil && st.IsDir() {
			dirs = append(dirs, m)
		}
	}
	return dirs
}

func runInUVEnv(ctx context.Context, repoRoot, envName string, pythonArgs []string) error {
	envDir := filepath.Join(repoRoot, "envs", envName)
	if _, err := os.Stat(filepath.Join(envDir, "pyproject.toml")); err != nil {
		return fmt.Errorf("missing uv project for env %q: %w", envName, err)
	}

	args := append([]string{"run", "--quiet", "--no-progress", "--project", envDir, "python"}, pythonArgs...)
	cmd := exec.CommandContext(ctx, "uv", args...)
	cmd.Dir = repoRoot
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	srcPath := filepath.Join(repoRoot, "src")
	nvLibDirs := findVenvNvidiaLibDirs(envDir)
	nvLibPrefix := strings.Join(nvLibDirs, string(os.PathListSeparator))
	var cleanEnv []string
	hasLinkMode := false
	hasPythonPath := false
	hasLDLibPath := false
	hasUnbuffered := false
	hasNoProgress := false
	hasTqdmDisable := false
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "VIRTUAL_ENV=") {
			continue
		}
		if strings.HasPrefix(kv, "UV_LINK_MODE=") {
			hasLinkMode = true
		}
		if strings.HasPrefix(kv, "PYTHONUNBUFFERED=") {
			hasUnbuffered = true
		}
		if strings.HasPrefix(kv, "UV_NO_PROGRESS=") {
			hasNoProgress = true
		}
		if strings.HasPrefix(kv, "TQDM_DISABLE=") {
			hasTqdmDisable = true
		}
		if strings.HasPrefix(kv, "PYTHONPATH=") {
			hasPythonPath = true
			existing := strings.TrimPrefix(kv, "PYTHONPATH=")
			if existing != "" {
				kv = "PYTHONPATH=" + srcPath + string(os.PathListSeparator) + existing
			} else {
				kv = "PYTHONPATH=" + srcPath
			}
		}
		if strings.HasPrefix(kv, "LD_LIBRARY_PATH=") {
			hasLDLibPath = true
			if nvLibPrefix != "" {
				existing := strings.TrimPrefix(kv, "LD_LIBRARY_PATH=")
				if existing != "" {
					kv = "LD_LIBRARY_PATH=" + nvLibPrefix + string(os.PathListSeparator) + existing
				} else {
					kv = "LD_LIBRARY_PATH=" + nvLibPrefix
				}
			}
		}
		cleanEnv = append(cleanEnv, kv)
	}
	if !hasLinkMode {
		cleanEnv = append(cleanEnv, "UV_LINK_MODE=copy")
	}
	if !hasPythonPath {
		cleanEnv = append(cleanEnv, "PYTHONPATH="+srcPath)
	}
	if !hasLDLibPath && nvLibPrefix != "" {
		cleanEnv = append(cleanEnv, "LD_LIBRARY_PATH="+nvLibPrefix)
	}
	if !hasUnbuffered {
		cleanEnv = append(cleanEnv, "PYTHONUNBUFFERED=1")
	}
	if !hasNoProgress {
		cleanEnv = append(cleanEnv, "UV_NO_PROGRESS=1")
	}
	if !hasTqdmDisable {
		cleanEnv = append(cleanEnv, "TQDM_DISABLE=1")
	}
	cmd.Env = cleanEnv

	fmt.Printf("\n[bench] >>> (%s) %s\n", envName, filepath.Base(pythonArgs[0]))
	return cmd.Run()
}

func canCoalesceStreamingSpec(spec aggregate.ModelSpec) bool {
	if spec.Backend != "uv" {
		return false
	}
	if spec.EnvName != "zipformer" && spec.EnvName != "paraformer" {
		return false
	}
	return spec.Stride == "full" || spec.DelayPolicy == "stability_holdback"
}

func strideTokenForSpec(spec aggregate.ModelSpec, cfg Config) string {
	if strings.EqualFold(spec.Stride, "full") {
		return "full"
	}
	if spec.Stride != "" {
		return spec.Stride
	}
	chunkMs := spec.FixedChunkMs
	if chunkMs <= 0 {
		chunkMs = cfg.ChunkMs
	}
	if chunkMs <= 0 {
		chunkMs = 2000.0
	}
	return strconv.FormatFloat(chunkMs, 'f', -1, 64) + "ms"
}

func buildMultiStrideRunnerArgs(group []aggregate.ModelSpec, cfg Config, resultsSplitDir string) []string {
	first := group[0]
	args := []string{
		filepath.Join(cfg.RepoRoot, first.RunnerScript),
		"--mode", "online",
		"--dataset", cfg.DatasetPath,
	}
	if cfg.WavRoot != "" {
		args = append(args, "--wav-root", cfg.WavRoot)
	}
	if cfg.MaxSamples > 0 {
		args = append(args, "--max-samples", strconv.Itoa(cfg.MaxSamples))
	}
	if cfg.NoResume {
		args = append(args, "--no-resume")
	}
	if cfg.DeadlineEpoch > 0 {
		args = append(args, "--deadline-epoch", strconv.FormatFloat(cfg.DeadlineEpoch, 'f', 3, 64))
	}
	args = append(args, "--num-threads", strconv.Itoa(maxInt(cfg.SherpaThreads, 1)))
	provider := strings.TrimSpace(cfg.SherpaProvider)
	if provider == "" {
		provider = "auto"
	}
	args = append(args, "--provider", provider)
	if first.EnvName == "zipformer" && cfg.ZipformerQuant != "" {
		args = append(args, "--quant", cfg.ZipformerQuant)
	}
	if first.EnvName == "paraformer" && cfg.ParaformerQuant != "" {
		args = append(args, "--quant", cfg.ParaformerQuant)
	}
	hold := cfg.HoldTokens
	if hold < 0 {
		hold = 3
	}
	stable := cfg.StableUpdates
	if stable < 1 {
		stable = 2
	}
	args = append(args,
		"--hold-tokens", strconv.Itoa(hold),
		"--stable-updates", strconv.Itoa(stable),
	)
	for _, spec := range group {
		st := strideTokenForSpec(spec, cfg)
		runDir := filepath.Join(resultsSplitDir, spec.RunID)
		args = append(args, "--multi-stride-out", st+"="+runDir)
	}
	return args
}

// NormalizeCopyNEDelayPolicy validates and normalizes `--copyne-delay-policy`.
// Returns "" for default (use suite/spec default), or one of "stability_holdback", "immediate", "none".
func NormalizeCopyNEDelayPolicy(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "default":
		return "", nil
	case "stability_holdback":
		return "stability_holdback", nil
	case "immediate":
		return "immediate", nil
	case "none":
		return "none", nil
	default:
		return "", fmt.Errorf("unknown --copyne-delay-policy %q (valid: default, immediate, stability_holdback, none)", raw)
	}
}

func effectiveDelayPolicy(spec aggregate.ModelSpec, cfg Config) string {
	if spec.EnvName != "copyne" {
		return spec.DelayPolicy
	}
	pol := strings.ToLower(strings.TrimSpace(cfg.CopyNEDelayPolicy))
	switch pol {
	case "", "default":
		return spec.DelayPolicy
	case "none":
		return ""
	case "immediate", "stability_holdback":
		// Preserve full-utterance reference rows in stride ablation (`full`),
		// while overriding chunked CopyNE specs (`delayed`, `ablation` 160ms/500ms/2000ms)
		// and enabling streaming CopyNE in `baseline`.
		if spec.DelayPolicy != "" || !aggregate.IsDelaySuite(cfg.Suite) {
			return pol
		}
		return ""
	default:
		return spec.DelayPolicy
	}
}

func buildPythonRunnerArgs(spec aggregate.ModelSpec, cfg Config, runDir string) []string {
	args := []string{filepath.Join(cfg.RepoRoot, spec.RunnerScript)}
	args = append(args, spec.RunnerArgs...)
	args = append(args, "--dataset", cfg.DatasetPath, "--out-dir", runDir)
	if cfg.WavRoot != "" {
		args = append(args, "--wav-root", cfg.WavRoot)
	}
	if spec.UsesHotwords && cfg.NEVocabPath != "" {
		args = append(args, "--ne-vocab", cfg.NEVocabPath)
	}
	if cfg.MaxSamples > 0 {
		args = append(args, "--max-samples", strconv.Itoa(cfg.MaxSamples))
	}
	if cfg.NoResume {
		args = append(args, "--no-resume")
	}
	if cfg.DeadlineEpoch > 0 {
		args = append(args, "--deadline-epoch", strconv.FormatFloat(cfg.DeadlineEpoch, 'f', 3, 64))
	}

	switch spec.EnvName {
	case "copyne":
		if cfg.CopyNECheckpoint != "" {
			args = append(args, "--checkpoint", cfg.CopyNECheckpoint)
		}
		args = append(args, "--batch-size", strconv.Itoa(maxInt(cfg.CopyNEBatchSize, 1)))
		if cfg.CopyNEPrecision != "" {
			args = append(args, "--precision", cfg.CopyNEPrecision)
		}
		if cfg.CopyNECPUThreads > 0 {
			args = append(args, "--cpu-threads", strconv.Itoa(cfg.CopyNECPUThreads))
		}
		if cfg.CopyNEFbankCache != "" {
			args = append(args, "--fbank-cache-dir", cfg.CopyNEFbankCache)
		}
	case "zipformer", "paraformer":
		args = append(args, "--num-threads", strconv.Itoa(maxInt(cfg.SherpaThreads, 1)))
		provider := strings.TrimSpace(cfg.SherpaProvider)
		if provider == "" {
			provider = "auto"
		}
		args = append(args, "--provider", provider)
		if spec.IsStreaming && spec.DelayPolicy == "" {
			args = append(args, "--chunk-ms", strconv.FormatFloat(cfg.ChunkMs, 'f', -1, 64))
		}
		if spec.EnvName == "zipformer" && cfg.ZipformerQuant != "" {
			args = append(args, "--quant", cfg.ZipformerQuant)
		}
		if spec.EnvName == "paraformer" && cfg.ParaformerQuant != "" {
			args = append(args, "--quant", cfg.ParaformerQuant)
		}
	}
	delayPolicy := effectiveDelayPolicy(spec, cfg)
	if delayPolicy != "" {
		chunkMs := spec.FixedChunkMs
		if chunkMs <= 0 {
			chunkMs = cfg.ChunkMs
		}
		if chunkMs <= 0 {
			chunkMs = 2000.0
		}
		args = append(args,
			"--delay-policy", delayPolicy,
			"--chunk-ms", strconv.FormatFloat(chunkMs, 'f', -1, 64),
		)
		if delayPolicy == "stability_holdback" {
			hold := cfg.HoldTokens
			if hold < 0 {
				hold = 3
			}
			stable := cfg.StableUpdates
			if stable < 1 {
				stable = 2
			}
			args = append(args,
				"--hold-tokens", strconv.Itoa(hold),
				"--stable-updates", strconv.Itoa(stable),
			)
		}
	}
	return args
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func defaultTimestampsPath(datasetPath, explicit string) string {
	if strings.TrimSpace(explicit) != "" {
		return explicit
	}
	ext := filepath.Ext(datasetPath)
	cand := strings.TrimSuffix(datasetPath, ext) + ".char_timestamps.json"
	if st, err := os.Stat(cand); err == nil && !st.IsDir() {
		return cand
	}
	return ""
}

// EvaluateRunDir evaluates `<runDir>/pred.asr` in-process in Go and writes `<runDir>/metrics.json`.
func EvaluateRunDir(datasetPath, neVocabPath, runDir, explicitASR string, opts metrics.EvalOptions) (metrics.EvalResult, error) {
	asrPath := explicitASR
	if asrPath == "" {
		asrPath = filepath.Join(runDir, "pred.asr")
	}
	if opts.CommitTracePath == "" {
		traceCand := filepath.Join(runDir, "commit_trace.jsonl")
		if st, err := os.Stat(traceCand); err == nil && !st.IsDir() {
			opts.CommitTracePath = traceCand
		}
	}
	opts.TimestampsPath = defaultTimestampsPath(datasetPath, opts.TimestampsPath)
	res, err := metrics.EvaluateASRFile(datasetPath, asrPath, neVocabPath, opts)
	if err != nil {
		return metrics.EvalResult{}, err
	}
	if err := iox.WriteJSON(filepath.Join(runDir, "metrics.json"), res); err != nil {
		return metrics.EvalResult{}, err
	}
	return res, nil
}

// EvaluateSplitDir evaluates all completed baseline runs under resultsSplitDir and writes summary.md/csv/json.
func EvaluateSplitDir(datasetPath, neVocabPath, resultsSplitDir string, opts metrics.EvalOptions) (aggregate.SummaryArtifacts, error) {
	return EvaluateSplitDirForSuite("baseline", datasetPath, neVocabPath, resultsSplitDir, opts)
}

// EvaluateSplitDirForSuite evaluates all completed runs for a suite ("baseline" or "delayed").
func EvaluateSplitDirForSuite(suite, datasetPath, neVocabPath, resultsSplitDir string, opts metrics.EvalOptions) (aggregate.SummaryArtifacts, error) {
	catalog, err := aggregate.ModelsForSuite(suite)
	if err != nil {
		return aggregate.SummaryArtifacts{}, err
	}
	for _, spec := range catalog {
		rdir := filepath.Join(resultsSplitDir, spec.RunID)
		predPath := filepath.Join(rdir, "pred.asr")
		if st, err := os.Stat(predPath); err != nil || st.IsDir() {
			continue
		}
		m, err := EvaluateRunDir(datasetPath, neVocabPath, rdir, "", opts)
		if err != nil {
			return aggregate.SummaryArtifacts{}, fmt.Errorf("evaluate %s: %w", spec.RunID, err)
		}
		if m.Delay != nil && m.Delay.AlgoCommitLagMeanMs != nil && m.Delay.E2ECommitLagMeanMs != nil {
			fmt.Printf("[eval] %s: NE-CER=%.2f%% | U-CER=%.2f%% | NE-Recall=%.2f%% | Algo-Lag=%.1fms | E2E-Lag=%.1fms\n",
				spec.RunID, m.NECER, m.UCER, m.NERecall, *m.Delay.AlgoCommitLagMeanMs, *m.Delay.E2ECommitLagMeanMs)
		} else {
			fmt.Printf("[eval] %s: NE-CER=%.2f%% | U-CER=%.2f%% | NE-Recall=%.2f%%\n",
				spec.RunID, m.NECER, m.UCER, m.NERecall)
		}
	}
	arts, err := aggregate.SaveSummaryArtifactsForSuite(suite, resultsSplitDir)
	if err != nil {
		return aggregate.SummaryArtifacts{}, err
	}
	fmt.Print("\n" + aggregate.RenderRequirementMarkdown(arts.Rows))
	hasDelay := aggregate.IsDelaySuite(suite)
	if !hasDelay {
		for _, r := range arts.Rows {
			if r.AlgoCommitLagMeanMs != nil || r.MeanRevisions != nil {
				hasDelay = true
				break
			}
		}
	}
	if hasDelay {
		fmt.Print("\n" + aggregate.RenderDelayLagMarkdown(arts.Rows))
	}
	fmt.Printf("[eval] Saved summary: %s and %s\n", arts.Markdown, arts.CSV)
	return arts, nil
}

func familyRunPriority(family string) int {
	switch strings.ToLower(strings.TrimSpace(family)) {
	case "copyne":
		return 0
	case "paraformer":
		return 1
	case "zipformer":
		return 2
	default:
		return 3
	}
}

func orderSpecsForRun(specs []aggregate.ModelSpec) []aggregate.ModelSpec {
	ordered := make([]aggregate.ModelSpec, len(specs))
	copy(ordered, specs)
	sort.SliceStable(ordered, func(i, j int) bool {
		return familyRunPriority(ordered[i].Family) < familyRunPriority(ordered[j].Family)
	})
	return ordered
}

func RunBenchmark(ctx context.Context, cfg Config) error {
	suite := strings.TrimSpace(cfg.Suite)
	if suite == "" {
		suite = "baseline"
	}
	normCopyNEPolicy, err := NormalizeCopyNEDelayPolicy(cfg.CopyNEDelayPolicy)
	if err != nil {
		return err
	}
	cfg.CopyNEDelayPolicy = normCopyNEPolicy
	catalog, err := aggregate.ModelsForSuite(suite)
	if err != nil {
		return err
	}

	var selected []aggregate.ModelSpec
	if len(cfg.ModelIDs) == 0 {
		selected = catalog
	} else {
		for _, id := range cfg.ModelIDs {
			spec, ok := aggregate.FindModelInSuite(suite, id)
			if !ok {
				return fmt.Errorf("unknown model run_id %q for suite %q (use `bench-asr list-models --suite %s`)", id, suite, suite)
			}
			selected = append(selected, spec)
		}
	}

	selected = orderSpecsForRun(selected)

	splitName := strings.TrimSuffix(filepath.Base(cfg.DatasetPath), filepath.Ext(cfg.DatasetPath))
	resultsSplitDir := filepath.Join(cfg.ResultsRoot, splitName)
	if err := os.MkdirAll(resultsSplitDir, 0o755); err != nil {
		return err
	}

	evalOpts := metrics.EvalOptions{
		NormalizeNumbers:  cfg.NormalizeNumbers,
		CaseSensitive:     cfg.CaseSensitive,
		MinNELen:          maxInt(cfg.MinNELen, 1),
		ComputeWER:        true,
		IncludeStrictNoTN: true,
		TimestampsPath:    cfg.TimestampsPath,
	}

	effectiveDeadline := cfg.DeadlineEpoch
	if effectiveDeadline <= 0 {
		if raw := strings.TrimSpace(os.Getenv("BENCH_DEADLINE_EPOCH")); raw != "" {
			if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 {
				effectiveDeadline = parsed
			}
		}
	}
	cfg.DeadlineEpoch = effectiveDeadline

	type runFailure struct {
		runID string
		err   error
	}
	var failures []runFailure
	deadlineHit := false

	if !cfg.SkipInference {
		for i := 0; i < len(selected); {
			spec := selected[i]
			if effectiveDeadline > 0 && float64(time.Now().Unix()) >= effectiveDeadline {
				fmt.Printf("[bench] Deadline reached before %s; stopping cleanly to finalize summaries.\n", spec.RunID)
				deadlineHit = true
				break
			}

			// Coalesce consecutive streaming ablation configs of the same model family into ONE single causal pass.
			group := []aggregate.ModelSpec{spec}
			if canCoalesceStreamingSpec(spec) {
				for j := i + 1; j < len(selected); j++ {
					nxt := selected[j]
					if nxt.EnvName == spec.EnvName && canCoalesceStreamingSpec(nxt) {
						group = append(group, nxt)
					} else {
						break
					}
				}
			}

			var runErr error
			groupTag := spec.RunID
			if len(group) >= 2 {
				strides := make([]string, len(group))
				for k, s := range group {
					strides[k] = strideTokenForSpec(s, cfg)
				}
				groupTag = fmt.Sprintf("%s[%s]", spec.EnvName, strings.Join(strides, "+"))
				fmt.Printf("[bench] Coalescing %d %s strides into single causal pass: %s\n", len(group), spec.EnvName, strings.Join(strides, ", "))
				pyArgs := buildMultiStrideRunnerArgs(group, cfg, resultsSplitDir)
				runErr = runInUVEnv(ctx, cfg.RepoRoot, spec.EnvName, pyArgs)
			} else {
				runDir := filepath.Join(resultsSplitDir, spec.RunID)
				switch spec.Backend {
				case "uv":
					pyArgs := buildPythonRunnerArgs(spec, cfg, runDir)
					runErr = runInUVEnv(ctx, cfg.RepoRoot, spec.EnvName, pyArgs)
				default:
					runErr = fmt.Errorf("unsupported backend %q for %s", spec.Backend, spec.RunID)
				}
			}

			var exitErr *exec.ExitError
			if runErr != nil && errors.As(runErr, &exitErr) && exitErr.ExitCode() == DeadlineExitCode {
				fmt.Printf("[bench] %s exited cleanly at 11.5h deadline (exit %d); evaluating completed subset.\n", groupTag, DeadlineExitCode)
				deadlineHit = true
				runErr = nil
			}

			if runErr != nil {
				failures = append(failures, runFailure{runID: groupTag, err: runErr})
				fmt.Fprintf(os.Stderr, "[bench] ERROR in %s: %v\n", groupTag, runErr)
				if !cfg.ContinueOnError {
					return runErr
				}
				i += len(group)
				continue
			}

			for _, gSpec := range group {
				runDir := filepath.Join(resultsSplitDir, gSpec.RunID)
				predPath := filepath.Join(runDir, "pred.asr")
				if st, err := os.Stat(predPath); err == nil && !st.IsDir() {
					m, err := EvaluateRunDir(cfg.DatasetPath, cfg.NEVocabPath, runDir, "", evalOpts)
					if err != nil {
						return fmt.Errorf("evaluate %s: %w", gSpec.RunID, err)
					}
					neWER, uWER := 0.0, 0.0
					if m.NEWER != nil {
						neWER = *m.NEWER
					}
					if m.UWER != nil {
						uWER = *m.UWER
					}
					fmt.Printf("[eval] %s: CER=%.2f%% | NE-CER=%.2f%% | NE-WER=%.2f%% | U-CER=%.2f%% | U-WER=%.2f%% | NE-Recall=%.2f%% (NE S/D/I/N=%d/%d/%d/%d, U S/D/I/N=%d/%d/%d/%d)\n",
						gSpec.RunID, m.CER, m.NECER, neWER, m.UCER, uWER, m.NERecall,
						m.NES, m.NED, m.NEI, m.NEN, m.US, m.UD, m.UI, m.UN)
				}
			}
			i += len(group)
			if deadlineHit {
				break
			}
		}
	}

	if _, err := EvaluateSplitDirForSuite(suite, cfg.DatasetPath, cfg.NEVocabPath, resultsSplitDir, evalOpts); err != nil {
		return err
	}

	// Auto-evaluate test-ne subset if full test_addne.json was run.
	testNEPath := filepath.Join(cfg.RepoRoot, "data_to_upload", "aishell_dataset", "test-ne.json")
	if filepath.Base(cfg.DatasetPath) == "test_addne.json" {
		if st, err := os.Stat(testNEPath); err == nil && !st.IsDir() {
			fmt.Println("\n[bench] Full test_addne.json completed; also evaluating test-ne subset from same .asr outputs...")
			subDir := filepath.Join(cfg.ResultsRoot, "test-ne_from_test_addne")
			if err := os.MkdirAll(subDir, 0o755); err != nil {
				return err
			}
			for _, spec := range catalog {
				srcRun := filepath.Join(resultsSplitDir, spec.RunID)
				if _, err := os.Stat(filepath.Join(srcRun, "pred.asr")); err != nil {
					continue
				}
				dstRun := filepath.Join(subDir, spec.RunID)
				if err := os.MkdirAll(dstRun, 0o755); err != nil {
					return err
				}
				for _, fname := range []string{"pred.asr", "timing.json", "commit_trace.jsonl"} {
					if raw, err := os.ReadFile(filepath.Join(srcRun, fname)); err == nil {
						if err := os.WriteFile(filepath.Join(dstRun, fname), raw, 0o644); err != nil {
							return err
						}
					}
				}
			}
			subOpts := evalOpts
			subOpts.MinNELen = 2
			subOpts.TimestampsPath = ""
			if _, err := EvaluateSplitDirForSuite(suite, testNEPath, cfg.NEVocabPath, subDir, subOpts); err != nil {
				return err
			}
		}
	}

	if len(failures) > 0 {
		fmt.Fprintln(os.Stderr, "\n[bench] Completed with failures:")
		for _, f := range failures {
			fmt.Fprintf(os.Stderr, "  - %s: %v\n", f.runID, f.err)
		}
		return fmt.Errorf("%d model run(s) failed", len(failures))
	}
	if deadlineHit {
		return ErrDeadlineReached
	}
	return nil
}
