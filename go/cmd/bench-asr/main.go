package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"bench-context-asr/internal/aggregate"
	"bench-context-asr/internal/doubao"
	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/metrics"
	"bench-context-asr/internal/orchestrator"
)

func detectRepoRoot() string {
	if wd, err := os.Getwd(); err == nil {
		if _, err := os.Stat(filepath.Join(wd, "data_to_upload")); err == nil {
			return wd
		}
	}
	if exe, err := os.Executable(); err == nil {
		p := filepath.Dir(filepath.Dir(exe)) // bin/bench-asr -> repo root
		if _, err := os.Stat(filepath.Join(p, "data_to_upload")); err == nil {
			return p
		}
	}
	wd, _ := os.Getwd()
	return wd
}

func usage() {
	fmt.Fprintln(os.Stderr, `bench-asr — High-performance static Go CLI for Contextual & Streaming ASR Benchmark

Subcommands:
  run              Run selected or all 12 benchmark configurations, evaluate, and render tables
  eval             Evaluate a single run dir (.asr) or aggregate a full results split dir
  doubao           Run Volcengine Doubao Seed-ASR 2.0 inference natively in Go
  list-models      List all 12 benchmark model run_ids and backends
  change-wav-path  Rewrite dataset JSONL wav paths (drop-in Go replacement for scripts/change_wav_path.py)
  json-to-text     Convert dataset JSONL to CopyNE '<key> <txt>' text format

Run 'bench-asr <subcommand> -h' for flags.`)
}

type stringList []string

func (s *stringList) String() string { return strings.Join(*s, ",") }
func (s *stringList) Set(v string) error {
	for _, p := range strings.Split(v, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			*s = append(*s, p)
		}
	}
	return nil
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(1)
	}
	sub := os.Args[1]
	if sub == "-h" || sub == "--help" || sub == "help" {
		usage()
		return
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	repoRoot := detectRepoRoot()

	switch sub {
	case "list-models":
		fs := flag.NewFlagSet("list-models", flag.ExitOnError)
		suite := fs.String("suite", "baseline", "Suite: baseline (12 configs) | delayed (9 S2+H3 @ 2000ms configs)")
		_ = fs.Parse(os.Args[2:])
		list, err := aggregate.ModelsForSuite(*suite)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[bench] %v\n", err)
			os.Exit(1)
		}
		for _, m := range list {
			fmt.Printf("%-36s | model=%-10s | option=%-10s | env=%-10s | %s\n", m.RunID, m.Family, m.Mode, m.EnvName, m.DisplayName)
		}

	case "run":
		fs := flag.NewFlagSet("run", flag.ExitOnError)
		var models stringList
		var modelFamilies stringList
		var modelOptions stringList
		suite := fs.String("suite", "baseline", "Suite: baseline | delayed (generalized Stability+Holdback)")
		dataset := fs.String("dataset", filepath.Join(repoRoot, "data_to_upload/aishell_dataset/test-ne.json"), "Dataset JSONL")
		neVocab := fs.String("ne-vocab", filepath.Join(repoRoot, "data_to_upload/aishell_vocab/test_ne.vocab"), "NE vocabulary JSON")
		timestampsPath := fs.String("timestamps", "", "Optional shared reference char timestamps JSON (auto-detected if next to dataset)")
		wavRoot := fs.String("wav-root", "", "Optional audio root dir")
		resultsRoot := fs.String("results-root", filepath.Join(repoRoot, "results"), "Base results output dir")
		fs.Var(&models, "models", "Comma-separated or repeated exact run_ids (default: all in suite)")
		fs.Var(&modelFamilies, "model", "Model family filter: copyne, qwen3_asr, zipformer, paraformer, voxtral, doubao (comma-separated or repeated)")
		fs.Var(&modelOptions, "option", "Option/mode filter: wo_hotword, w_hotword, offline, online (comma-separated or repeated)")
		skipInf := fs.Bool("skip-inference", false, "Only run evaluation and summary aggregation")
		contErr := fs.Bool("continue-on-error", false, "Continue remaining models on error")
		maxSamples := fs.Int("max-samples", 0, "Limit utterances for smoke testing (0 = all)")
		noResume := fs.Bool("no-resume", false, "Ignore existing checkpoints")
		noNormNum := fs.Bool("no-normalize-numbers", false, "Disable Arabic->Chinese numeral TN in eval")
		caseSens := fs.Bool("case-sensitive", false, "Case-sensitive ASCII evaluation")
		minNELen := fs.Int("min-ne-len", 1, "Minimum NE char length to evaluate")
		copyneCkpt := fs.String("copyne-checkpoint", "", "Explicit CopyNE checkpoint path")
		copyneBS := fs.Int("copyne-batch-size", 1, "CopyNE batch size")
		qwenBS := fs.Int("qwen-batch-size", 1, "Qwen3-ASR batch size")
		voxtralBS := fs.Int("voxtral-batch-size", 1, "Voxtral offline batch size")
		useKernels := fs.Bool("use-kernels", false, "Enable Transformers Hub kernels for Qwen3-ASR / Voxtral")
		sherpaThreads := fs.Int("sherpa-threads", 4, "sherpa-onnx CPU threads")
		chunkMs := fs.Float64("chunk-ms", 0.0, "Streaming/commit chunk size in ms (default: 160 for baseline, 2000 for delayed)")
		holdTokens := fs.Int("hold-tokens", 3, "Trailing holdback H for --suite delayed")
		stableUpdates := fs.Int("stable-updates", 2, "Consecutive stable updates S for --suite delayed")
		paraQuant := fs.String("paraformer-quant", "fp32", "Paraformer ONNX precision: fp32 | int8")
		doubaoTier := fs.String("doubao-tier", "express", "Doubao tier: express | standard")
		doubaoConc := fs.Int("doubao-concurrency", 4, "Doubao concurrent requests")
		_ = fs.Parse(os.Args[2:])

		// Also allow extra positional model IDs after flags if user writes `--models a b`
		if fs.NArg() > 0 {
			models = append(models, fs.Args()...)
		}

		resolvedChunkMs := *chunkMs
		if resolvedChunkMs <= 0 {
			if strings.EqualFold(strings.TrimSpace(*suite), "delayed") {
				resolvedChunkMs = 2000.0
			} else {
				resolvedChunkMs = 160.0
			}
		}

		resolvedModels, err := aggregate.ResolveModelsForSuite(*suite, models, modelFamilies, modelOptions)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[bench] invalid selection: %v\n", err)
			os.Exit(1)
		}

		cfg := orchestrator.Config{
			RepoRoot:          repoRoot,
			Suite:             *suite,
			DatasetPath:       *dataset,
			NEVocabPath:       *neVocab,
			TimestampsPath:    *timestampsPath,
			WavRoot:           *wavRoot,
			ResultsRoot:       *resultsRoot,
			ModelIDs:          resolvedModels,
			SkipInference:     *skipInf,
			ContinueOnError:   *contErr,
			MaxSamples:        *maxSamples,
			NoResume:          *noResume,
			NormalizeNumbers:  !*noNormNum,
			CaseSensitive:     *caseSens,
			MinNELen:          *minNELen,
			CopyNECheckpoint:  *copyneCkpt,
			CopyNEBatchSize:   *copyneBS,
			QwenBatchSize:     *qwenBS,
			VoxtralBatchSize:  *voxtralBS,
			UseKernels:        *useKernels,
			SherpaThreads:     *sherpaThreads,
			ChunkMs:           resolvedChunkMs,
			HoldTokens:        *holdTokens,
			StableUpdates:     *stableUpdates,
			ParaformerQuant:   *paraQuant,
			DoubaoTier:        *doubaoTier,
			DoubaoConcurrency: *doubaoConc,
		}
		if err := orchestrator.RunBenchmark(ctx, cfg); err != nil {
			fmt.Fprintf(os.Stderr, "[bench] fatal: %v\n", err)
			os.Exit(1)
		}

	case "eval":
		fs := flag.NewFlagSet("eval", flag.ExitOnError)
		suite := fs.String("suite", "baseline", "Suite: baseline | delayed")
		dataset := fs.String("dataset", filepath.Join(repoRoot, "data_to_upload/aishell_dataset/test-ne.json"), "Reference dataset JSONL")
		neVocab := fs.String("ne-vocab", filepath.Join(repoRoot, "data_to_upload/aishell_vocab/test_ne.vocab"), "NE vocabulary JSON")
		timestampsPath := fs.String("timestamps", "", "Optional shared reference char timestamps JSON (auto-detected if next to dataset)")
		runDir := fs.String("run-dir", "", "Evaluate single run directory containing pred.asr")
		asrFile := fs.String("asr-file", "", "Optional explicit .asr file path")
		resultsDir := fs.String("results-dir", "", "Evaluate all runs in split directory and emit summary.md/csv/json")
		noNormNum := fs.Bool("no-normalize-numbers", false, "Disable Arabic->Chinese numeral TN")
		caseSens := fs.Bool("case-sensitive", false, "Case-sensitive ASCII evaluation")
		minNELen := fs.Int("min-ne-len", 1, "Minimum NE length")
		_ = fs.Parse(os.Args[2:])

		opts := metrics.EvalOptions{
			NormalizeNumbers:  !*noNormNum,
			CaseSensitive:     *caseSens,
			MinNELen:          *minNELen,
			ComputeWER:        true,
			IncludeStrictNoTN: true,
			TimestampsPath:    *timestampsPath,
		}
		if *runDir != "" {
			m, err := orchestrator.EvaluateRunDir(*dataset, *neVocab, *runDir, *asrFile, opts)
			if err != nil {
				fmt.Fprintf(os.Stderr, "[eval] error: %v\n", err)
				os.Exit(1)
			}
			neWER, uWER := 0.0, 0.0
			if m.NEWER != nil {
				neWER = *m.NEWER
			}
			if m.UWER != nil {
				uWER = *m.UWER
			}
			fmt.Printf("[eval] %s: CER=%.2f%% | NE-CER=%.2f%% | NE-WER=%.2f%% | U-CER=%.2f%% | U-WER=%.2f%% | NE-Recall=%.2f%% (NE S/D/I/N=%d/%d/%d/%d, U S/D/I/N=%d/%d/%d/%d)\n",
				filepath.Base(*runDir), m.CER, m.NECER, neWER, m.UCER, uWER, m.NERecall,
				m.NES, m.NED, m.NEI, m.NEN, m.US, m.UD, m.UI, m.UN)
			if m.Delay != nil && m.Delay.AlgoCommitLagMeanMs != nil && m.Delay.E2ECommitLagMeanMs != nil {
				fmt.Printf("[eval] %s delay: Algo-Lag=%.1fms | E2E-Lag=%.1fms | Aligned=%d | Revisions/utt=%.2f | Flush=%.1f%% | SpuriousNE=%.2f%%\n",
					filepath.Base(*runDir), *m.Delay.AlgoCommitLagMeanMs, *m.Delay.E2ECommitLagMeanMs,
					m.Delay.AlignedChars, m.Delay.MeanRevisions, m.Delay.UncommittedFlushPct, m.Delay.SpuriousNEAudioPct)
			}
			return
		}
		if *resultsDir == "" {
			fmt.Fprintln(os.Stderr, "[eval] provide either --run-dir or --results-dir")
			os.Exit(1)
		}
		if _, err := orchestrator.EvaluateSplitDirForSuite(*suite, *dataset, *neVocab, *resultsDir, opts); err != nil {
			fmt.Fprintf(os.Stderr, "[eval] error: %v\n", err)
			os.Exit(1)
		}

	case "doubao":
		fs := flag.NewFlagSet("doubao", flag.ExitOnError)
		mode := fs.String("mode", "wo_hotword", "Mode: wo_hotword | w_hotword")
		dataset := fs.String("dataset", filepath.Join(repoRoot, "data_to_upload/aishell_dataset/test-ne.json"), "Dataset JSONL")
		neVocab := fs.String("ne-vocab", filepath.Join(repoRoot, "data_to_upload/aishell_vocab/test_ne.vocab"), "NE vocabulary JSON")
		wavRoot := fs.String("wav-root", "", "Optional audio root dir")
		outDir := fs.String("out-dir", "", "Output directory")
		tier := fs.String("tier", "express", "Recognition tier: express | standard")
		boostingID := fs.String("boosting-table-id", "", "Optional Volcengine boosting_table_id")
		maxHWChars := fs.Int("max-hotword-chars", 4800, "Max hotword chars in corpus.context")
		enableITN := fs.Bool("enable-itn", false, "Enable API ITN")
		enablePunc := fs.Bool("enable-punc", false, "Enable API punctuation")
		conc := fs.Int("concurrency", 4, "Concurrent API workers")
		timeout := fs.Int("timeout", 120, "Per-request timeout seconds")
		maxSamples := fs.Int("max-samples", 0, "Limit utterances (0 = all)")
		noResume := fs.Bool("no-resume", false, "Ignore checkpoints")
		_ = fs.Parse(os.Args[2:])
		if *outDir == "" {
			fmt.Fprintln(os.Stderr, "[doubao] --out-dir is required")
			os.Exit(1)
		}
		_, err := doubao.Run(ctx, doubao.RunConfig{
			Mode:            *mode,
			DatasetPath:     *dataset,
			NEVocabPath:     *neVocab,
			WavRoot:         *wavRoot,
			OutDir:          *outDir,
			Tier:            *tier,
			BoostingTableID: *boostingID,
			MaxHotwordChars: *maxHWChars,
			EnableITN:       *enableITN,
			EnablePunc:      *enablePunc,
			Concurrency:     *conc,
			TimeoutSec:      *timeout,
			MaxSamples:      *maxSamples,
			NoResume:        *noResume,
		})
		if errors.Is(err, doubao.ErrMissingAPIKey) {
			os.Exit(2)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "[doubao] error: %v\n", err)
			os.Exit(1)
		}

	case "change-wav-path":
		if len(os.Args) != 4 {
			fmt.Fprintln(os.Stderr, "Usage: bench-asr change-wav-path <dataset.json> <father_dir>")
			os.Exit(1)
		}
		if err := iox.ChangeWavPathInPlace(os.Args[2], os.Args[3]); err != nil {
			fmt.Fprintf(os.Stderr, "[change-wav-path] error: %v\n", err)
			os.Exit(1)
		}

	case "json-to-text":
		if len(os.Args) != 4 {
			fmt.Fprintln(os.Stderr, "Usage: bench-asr json-to-text <input.json> <output.text>")
			os.Exit(1)
		}
		if err := iox.JSONToText(os.Args[2], os.Args[3]); err != nil {
			fmt.Fprintf(os.Stderr, "[json-to-text] error: %v\n", err)
			os.Exit(1)
		}

	default:
		fmt.Fprintf(os.Stderr, "Unknown subcommand: %s\n\n", sub)
		usage()
		os.Exit(1)
	}
}
