package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"bench-context-asr/internal/aggregate"
	"bench-context-asr/internal/doubao"
	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/metrics"
)

type Config struct {
	RepoRoot         string
	Suite            string // "baseline" (default) | "delayed"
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

	// Per-model & delayed-policy tuning flags
	CopyNECheckpoint  string
	CopyNEBatchSize   int
	QwenBatchSize     int
	VoxtralBatchSize  int
	UseKernels        bool
	SherpaThreads     int
	ChunkMs           float64
	HoldTokens        int
	StableUpdates     int
	ParaformerQuant   string
	DoubaoTier        string
	DoubaoConcurrency int
}

func runInUVEnv(ctx context.Context, repoRoot, envName string, pythonArgs []string) error {
	envDir := filepath.Join(repoRoot, "envs", envName)
	if _, err := os.Stat(filepath.Join(envDir, "pyproject.toml")); err != nil {
		return fmt.Errorf("missing uv project for env %q: %w", envName, err)
	}

	args := append([]string{"run", "--project", envDir, "python"}, pythonArgs...)
	cmd := exec.CommandContext(ctx, "uv", args...)
	cmd.Dir = repoRoot
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	srcPath := filepath.Join(repoRoot, "src")
	var cleanEnv []string
	hasLinkMode := false
	hasPythonPath := false
	hasUnbuffered := false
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
		if strings.HasPrefix(kv, "PYTHONPATH=") {
			hasPythonPath = true
			existing := strings.TrimPrefix(kv, "PYTHONPATH=")
			if existing != "" {
				kv = "PYTHONPATH=" + srcPath + string(os.PathListSeparator) + existing
			} else {
				kv = "PYTHONPATH=" + srcPath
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
	if !hasUnbuffered {
		cleanEnv = append(cleanEnv, "PYTHONUNBUFFERED=1")
	}
	cmd.Env = cleanEnv

	fmt.Printf("\n[bench] >>> (%s) uv %s\n", envName, strings.Join(args, " "))
	return cmd.Run()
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

	switch spec.EnvName {
	case "copyne":
		if cfg.CopyNECheckpoint != "" {
			args = append(args, "--checkpoint", cfg.CopyNECheckpoint)
		}
		args = append(args, "--batch-size", strconv.Itoa(maxInt(cfg.CopyNEBatchSize, 1)))
	case "qwen3_asr":
		args = append(args, "--batch-size", strconv.Itoa(maxInt(cfg.QwenBatchSize, 1)))
		if cfg.UseKernels {
			args = append(args, "--use-kernels")
		}
	case "zipformer", "paraformer":
		args = append(args, "--num-threads", strconv.Itoa(maxInt(cfg.SherpaThreads, 1)))
		if spec.IsStreaming && spec.DelayPolicy == "" {
			args = append(args, "--chunk-ms", strconv.FormatFloat(cfg.ChunkMs, 'f', -1, 64))
		}
		if spec.EnvName == "paraformer" && cfg.ParaformerQuant != "" {
			args = append(args, "--quant", cfg.ParaformerQuant)
		}
	case "voxtral":
		if !spec.IsStreaming {
			args = append(args, "--batch-size", strconv.Itoa(maxInt(cfg.VoxtralBatchSize, 1)))
		}
		if cfg.UseKernels {
			args = append(args, "--use-kernels")
		}
	}
	if spec.DelayPolicy != "" {
		chunkMs := cfg.ChunkMs
		if chunkMs <= 0 {
			chunkMs = 2000.0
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
			"--delay-policy", spec.DelayPolicy,
			"--chunk-ms", strconv.FormatFloat(chunkMs, 'f', -1, 64),
			"--hold-tokens", strconv.Itoa(hold),
			"--stable-updates", strconv.Itoa(stable),
		)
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
	if strings.EqualFold(strings.TrimSpace(suite), "delayed") {
		fmt.Print("\n" + aggregate.RenderDelayLagMarkdown(arts.Rows))
	}
	fmt.Printf("[eval] Saved summary: %s and %s\n", arts.Markdown, arts.CSV)
	return arts, nil
}

func RunBenchmark(ctx context.Context, cfg Config) error {
	suite := strings.TrimSpace(cfg.Suite)
	if suite == "" {
		suite = "baseline"
	}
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

	type runFailure struct {
		runID string
		err   error
	}
	var failures []runFailure

	if !cfg.SkipInference {
		for _, spec := range selected {
			runDir := filepath.Join(resultsSplitDir, spec.RunID)
			var runErr error
			skipped := false

			switch spec.Backend {
			case "uv":
				pyArgs := buildPythonRunnerArgs(spec, cfg, runDir)
				runErr = runInUVEnv(ctx, cfg.RepoRoot, spec.EnvName, pyArgs)
			case "go_doubao":
				dbCfg := doubao.RunConfig{
					Mode:        spec.Mode,
					DatasetPath: cfg.DatasetPath,
					NEVocabPath: cfg.NEVocabPath,
					WavRoot:     cfg.WavRoot,
					OutDir:      runDir,
					Tier:        cfg.DoubaoTier,
					Concurrency: cfg.DoubaoConcurrency,
					MaxSamples:  cfg.MaxSamples,
					NoResume:    cfg.NoResume,
				}
				var err error
				if spec.DelayPolicy != "" {
					chunkMs := cfg.ChunkMs
					if chunkMs <= 0 {
						chunkMs = 2000.0
					}
					fmt.Printf("\n[bench] >>> (native-go) doubao delayed %s (S%d+H%d @ %.0fms) -> %s\n",
						spec.Mode, cfg.StableUpdates, cfg.HoldTokens, chunkMs, runDir)
					_, err = doubao.RunDelayed(ctx, dbCfg, chunkMs, cfg.HoldTokens, cfg.StableUpdates)
				} else {
					fmt.Printf("\n[bench] >>> (native-go) doubao %s -> %s\n", spec.Mode, runDir)
					_, err = doubao.Run(ctx, dbCfg)
				}
				if errors.Is(err, doubao.ErrMissingAPIKey) {
					fmt.Printf("[bench] Notice: %s skipped (VOLCENGINE_API_KEY unset); continuing.\n", spec.RunID)
					skipped = true
				} else {
					runErr = err
				}
			default:
				runErr = fmt.Errorf("unsupported backend %q for %s", spec.Backend, spec.RunID)
			}

			if runErr != nil {
				failures = append(failures, runFailure{runID: spec.RunID, err: runErr})
				fmt.Fprintf(os.Stderr, "[bench] ERROR in %s: %v\n", spec.RunID, runErr)
				if !cfg.ContinueOnError {
					return runErr
				}
				continue
			}

			if !skipped {
				predPath := filepath.Join(runDir, "pred.asr")
				if st, err := os.Stat(predPath); err == nil && !st.IsDir() {
					m, err := EvaluateRunDir(cfg.DatasetPath, cfg.NEVocabPath, runDir, "", evalOpts)
					if err != nil {
						return fmt.Errorf("evaluate %s: %w", spec.RunID, err)
					}
					neWER, uWER := 0.0, 0.0
					if m.NEWER != nil {
						neWER = *m.NEWER
					}
					if m.UWER != nil {
						uWER = *m.UWER
					}
					fmt.Printf("[eval] %s: CER=%.2f%% | NE-CER=%.2f%% | NE-WER=%.2f%% | U-CER=%.2f%% | U-WER=%.2f%% | NE-Recall=%.2f%% (NE S/D/I/N=%d/%d/%d/%d, U S/D/I/N=%d/%d/%d/%d)\n",
						spec.RunID, m.CER, m.NECER, neWER, m.UCER, uWER, m.NERecall,
						m.NES, m.NED, m.NEI, m.NEN, m.US, m.UD, m.UI, m.UN)
				}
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
	return nil
}
