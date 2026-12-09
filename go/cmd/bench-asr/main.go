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
	fmt.Fprintln(os.Stderr, `bench-asr — High-performance static Go CLI for Streaming ASR Benchmark

Subcommands:
  run              Run selected or all self-hosted streaming benchmark configurations, evaluate, and render tables
  eval             Evaluate a single run dir (.asr) or aggregate a full results split dir
  list-models      List all streaming benchmark model run_ids and backends
  change-wav-path  Rewrite dataset JSONL wav paths (drop-in Go replacement for scripts/change_wav_path.py)
  json-to-text     Convert dataset JSONL to '<key> <txt>' text format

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
		suite := fs.String("suite", "baseline", "Suite: baseline (4 configs) | delayed (4 @ 2000ms) | ablation (16 configs: CopyNE/Zipformer/Paraformer x 160ms/500ms/2000ms/full)")
		_ = fs.Parse(os.Args[2:])
		list, err := aggregate.ModelsForSuite(*suite)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[bench] %v\n", err)
			os.Exit(1)
		}
		for _, m := range list {
			strideCol := m.Stride
			if strideCol == "" {
				strideCol = "native"
			}
			fmt.Printf("%-32s | model=%-10s | option=%-10s | stride=%-6s | env=%-10s | %s\n",
				m.RunID, m.Family, m.Mode, strideCol, m.EnvName, m.DisplayName)
		}

	case "run":
		fs := flag.NewFlagSet("run", flag.ExitOnError)
		var models stringList
		var modelFamilies stringList
		var modelOptions stringList
		var modelStrides stringList
		suite := fs.String("suite", "baseline", "Suite: baseline | delayed | ablation (CopyNE/Zipformer/Paraformer x 160ms/500ms/2000ms/full)")
		dataset := fs.String("dataset", filepath.Join(repoRoot, "data_to_upload/aishell_dataset/test-ne.json"), "Dataset JSONL")
		neVocab := fs.String("ne-vocab", filepath.Join(repoRoot, "data_to_upload/aishell_vocab/test_ne.vocab"), "NE vocabulary JSON")
		timestampsPath := fs.String("timestamps", "", "Optional shared reference char timestamps JSON (auto-detected if next to dataset)")
		wavRoot := fs.String("wav-root", "", "Optional audio root dir")
		resultsRoot := fs.String("results-root", filepath.Join(repoRoot, "results"), "Base results output dir")
		fs.Var(&models, "models", "Comma-separated or repeated exact run_ids (default: all in suite)")
		fs.Var(&modelFamilies, "model", "Model family filter: copyne, zipformer, paraformer (comma-separated or repeated)")
		fs.Var(&modelOptions, "option", "Option/mode filter: wo_hotword, w_hotword, online (comma-separated or repeated)")
		fs.Var(&modelStrides, "stride", "Stride filter (for --suite ablation): 160ms, 500ms, 2000ms, full (comma-separated or repeated)")
		skipInf := fs.Bool("skip-inference", false, "Only run evaluation and summary aggregation")
		contErr := fs.Bool("continue-on-error", false, "Continue remaining models on error")
		maxSamples := fs.Int("max-samples", 0, "Limit utterances for smoke testing (0 = all)")
		noResume := fs.Bool("no-resume", false, "Ignore existing checkpoints")
		noNormNum := fs.Bool("no-normalize-numbers", false, "Disable Arabic->Chinese numeral TN in eval")
		caseSens := fs.Bool("case-sensitive", false, "Case-sensitive ASCII evaluation")
		minNELen := fs.Int("min-ne-len", 1, "Minimum NE char length to evaluate")
		copyneCkpt := fs.String("copyne-checkpoint", "", "Explicit CopyNE checkpoint path")
		copyneBS := fs.Int("copyne-batch-size", 1, "CopyNE full-utterance batch size")
		copynePrec := fs.String("copyne-precision", "auto", "CopyNE compute precision: auto (fp16 on CUDA) | fp16 | fp32")
		copyneThreads := fs.Int("copyne-cpu-threads", 2, "CopyNE PyTorch intra-op CPU threads (2 per GPU on Kaggle 4 vCPUs)")
		copyneFbankCache := fs.String("copyne-fbank-cache", "", "Optional /tmp dir to cache CopyNE 80-mel fbank features across strides")
		copyneDelayPolicy := fs.String("copyne-delay-policy", "default", "CopyNE streaming policy override: default (suite default) | immediate (disjoint chunks, no delay) | stability_holdback | none")
		sherpaThreads := fs.Int("sherpa-threads", 2, "sherpa-onnx CPU threads (2 avoids HT thrash on 4-vCPU Kaggle)")
		sherpaProvider := fs.String("sherpa-provider", "auto", "sherpa-onnx execution provider: auto (cuda when GPU available) | cuda | cpu")
		chunkMs := fs.Float64("chunk-ms", 0.0, "Streaming/commit chunk size in ms (default: 160 for baseline, 2000 for delayed; fixed per config in ablation)")
		holdTokens := fs.Int("hold-tokens", 3, "Trailing holdback H for --suite delayed / ablation")
		stableUpdates := fs.Int("stable-updates", 2, "Consecutive stable updates S for --suite delayed / ablation")
		zipQuant := fs.String("zipformer-quant", "auto", "Zipformer ONNX precision: auto (fp16 on cuda, int8 on cpu) | fp16 | int8")
		paraQuant := fs.String("paraformer-quant", "auto", "Paraformer ONNX precision: auto (fp32) | fp32 | int8")
		deadlineEpoch := fs.Float64("deadline-epoch", 0.0, "Optional Unix epoch hard-exit deadline (or BENCH_DEADLINE_EPOCH env)")
		_ = fs.Parse(os.Args[2:])

		// Also allow extra positional model IDs after flags if user writes `--models a b`
		if fs.NArg() > 0 {
			models = append(models, fs.Args()...)
		}

		resolvedChunkMs := *chunkMs
		if resolvedChunkMs <= 0 {
			if aggregate.IsDelaySuite(*suite) {
				resolvedChunkMs = 2000.0
			} else {
				resolvedChunkMs = 160.0
			}
		}

		resolvedModels, err := aggregate.ResolveModelsFiltered(*suite, models, modelFamilies, modelOptions, modelStrides)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[bench] invalid selection: %v\n", err)
			os.Exit(1)
		}
		normCopyNEPolicy, err := orchestrator.NormalizeCopyNEDelayPolicy(*copyneDelayPolicy)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[bench] %v\n", err)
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
			CopyNEPrecision:   *copynePrec,
			CopyNECPUThreads:  *copyneThreads,
			CopyNEFbankCache:  *copyneFbankCache,
			CopyNEDelayPolicy: normCopyNEPolicy,
			SherpaThreads:     *sherpaThreads,
			SherpaProvider:    *sherpaProvider,
			ChunkMs:           resolvedChunkMs,
			HoldTokens:        *holdTokens,
			StableUpdates:     *stableUpdates,
			ZipformerQuant:    *zipQuant,
			ParaformerQuant:   *paraQuant,
			DeadlineEpoch:     *deadlineEpoch,
		}
		if err := orchestrator.RunBenchmark(ctx, cfg); err != nil {
			if errors.Is(err, orchestrator.ErrDeadlineReached) {
				fmt.Fprintf(os.Stderr, "[bench] %v\n", err)
				os.Exit(orchestrator.DeadlineExitCode)
			}
			fmt.Fprintf(os.Stderr, "[bench] fatal: %v\n", err)
			os.Exit(1)
		}

	case "eval":
		fs := flag.NewFlagSet("eval", flag.ExitOnError)
		suite := fs.String("suite", "baseline", "Suite: baseline | delayed | ablation")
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
