package textnorm

import (
	"bufio"
	"bytes"
	"compress/gzip"
	_ "embed"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"

	"bench-context-asr/internal/iox"
)

//go:embed dict.txt.gz
var embeddedDictGZ []byte

type baseDict struct {
	freq      map[string]int // word -> freq; 0 marks prefix-only entry (exact Jieba prefix-dict structure)
	totalFreq float64
	logTotal  float64
}

var (
	baseOnce sync.Once
	baseData *baseDict
	baseErr  error
)

func loadBaseDict() (*baseDict, error) {
	baseOnce.Do(func() {
		gz, err := gzip.NewReader(bytes.NewReader(embeddedDictGZ))
		if err != nil {
			baseErr = err
			return
		}
		defer gz.Close()

		d := &baseDict{
			freq: make(map[string]int, 550000),
		}
		sc := bufio.NewScanner(gz)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		total := int64(0)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			sp := strings.IndexByte(line, ' ')
			if sp <= 0 {
				continue
			}
			word := line[:sp]
			fv, err := strconv.Atoi(strings.TrimSpace(line[sp+1:]))
			if err != nil || fv <= 0 {
				continue
			}
			d.freq[word] = fv
			total += int64(fv)
			// Register all rune prefixes (Jieba prefix-dict trick for fast DAG building).
			runes := []rune(word)
			for l := 1; l < len(runes); l++ {
				pref := string(runes[:l])
				if _, exists := d.freq[pref]; !exists {
					d.freq[pref] = 0
				}
			}
		}
		if err := sc.Err(); err != nil {
			baseErr = err
			return
		}
		d.totalFreq = float64(total)
		d.logTotal = math.Log(d.totalFreq)
		baseData = d
	})
	return baseData, baseErr
}

// WordSegmenter provides thread-safe, zero-CGo Chinese DAG Viterbi word segmentation
// (matching Jieba's prefix-dict DP) plus whitespace segmentation for English.
type WordSegmenter struct {
	base      *baseDict
	extraFreq map[string]int // overlay for NE vocabulary (avoids mutating shared base dict)
	logTotal  float64
}

func NewWordSegmenter(neWords []string) (*WordSegmenter, error) {
	bd, err := loadBaseDict()
	if err != nil {
		return nil, err
	}
	ws := &WordSegmenter{
		base:      bd,
		extraFreq: make(map[string]int, len(neWords)*4),
		logTotal:  bd.logTotal,
	}
	ws.RegisterWords(neWords)
	return ws, nil
}

func (ws *WordSegmenter) RegisterWords(words []string) {
	extraTotal := 0.0
	for _, raw := range words {
		clean := stripIgnored(PreprocessText(raw, false, false, true))
		runes := []rune(clean)
		if len(runes) < 2 {
			continue
		}
		const neFreq = 100000
		if cur, ok := ws.extraFreq[clean]; !ok || cur < neFreq {
			ws.extraFreq[clean] = neFreq
			extraTotal += neFreq
			for l := 1; l < len(runes); l++ {
				pref := string(runes[:l])
				if _, ok := ws.extraFreq[pref]; !ok {
					if bv, bok := ws.base.freq[pref]; bok {
						ws.extraFreq[pref] = bv
					} else {
						ws.extraFreq[pref] = 0
					}
				}
			}
		}
	}
	if extraTotal > 0 {
		ws.logTotal = math.Log(math.Exp(ws.logTotal) + extraTotal)
	}
}

func (ws *WordSegmenter) lookup(s string) (int, bool) {
	if v, ok := ws.extraFreq[s]; ok {
		return v, true
	}
	v, ok := ws.base.freq[s]
	return v, ok
}

func stripIgnored(s string) string {
	var sb strings.Builder
	sb.Grow(len(s))
	for _, r := range s {
		if !IsIgnoredRune(r) {
			sb.WriteRune(r)
		}
	}
	return sb.String()
}

// SegmentChineseText runs exact Jieba DAG max-probability DP over cleaned Chinese text.
func (ws *WordSegmenter) SegmentChineseText(text string) []string {
	clean := stripIgnored(text)
	if clean == "" {
		return nil
	}
	runes := []rune(clean)
	n := len(runes)

	// Step 1: Build DAG of valid end indices for each start position k.
	dag := make([][]int, n)
	for k := 0; k < n; k++ {
		var ends []int
		for i := k; i < n; i++ {
			frag := string(runes[k : i+1])
			freq, ok := ws.lookup(frag)
			if !ok {
				break
			}
			if freq > 0 {
				ends = append(ends, i)
			}
		}
		if len(ends) == 0 {
			ends = append(ends, k)
		}
		dag[k] = ends
	}

	// Step 2: Backward Viterbi DP to pick max log-probability path.
	routeProb := make([]float64, n+1)
	routeEnd := make([]int, n)
	for idx := n - 1; idx >= 0; idx-- {
		bestProb := math.Inf(-1)
		bestEnd := idx
		for _, end := range dag[idx] {
			frag := string(runes[idx : end+1])
			f, _ := ws.lookup(frag)
			if f <= 0 {
				f = 1
			}
			prob := math.Log(float64(f)) - ws.logTotal + routeProb[end+1]
			if prob > bestProb {
				bestProb = prob
				bestEnd = end
			}
		}
		routeProb[idx] = bestProb
		routeEnd[idx] = bestEnd
	}

	// Step 3: Reconstruct segmented words.
	words := make([]string, 0, n/2+1)
	for x := 0; x < n; {
		y := routeEnd[x] + 1
		words = append(words, string(runes[x:y]))
		x = y
	}
	return words
}

// SegmentReferenceWithNESpans preserves every annotated NE span as an atomic word unit.
func (ws *WordSegmenter) SegmentReferenceWithNESpans(
	rawTxt string,
	neLst []iox.NESpan,
	caseSensitive bool,
	minNELen int,
) ([]string, []iox.NESpan) {
	if strings.ContainsRune(strings.TrimSpace(rawTxt), ' ') {
		return segmentWhitespaceRef(rawTxt, neLst, caseSensitive, minNELen)
	}

	normRunes := []rune(PreprocessText(rawTxt, false, caseSensitive, true))
	spans := make([]iox.NESpan, 0, len(neLst))
	for _, ne := range neLst {
		if ne.End-ne.Start+1 >= minNELen {
			spans = append(spans, ne)
		}
	}
	sort.Slice(spans, func(i, j int) bool {
		if spans[i].Start != spans[j].Start {
			return spans[i].Start < spans[j].Start
		}
		return spans[i].End < spans[j].End
	})

	words := make([]string, 0, len(normRunes)/2+2)
	neWordSpans := make([]iox.NESpan, 0, len(spans))
	cursor := 0
	for _, ne := range spans {
		if ne.Start > cursor && ne.Start <= len(normRunes) {
			words = append(words, ws.SegmentChineseText(string(normRunes[cursor:ne.Start]))...)
		}
		if ne.Start >= 0 && ne.End < len(normRunes) {
			neWord := stripIgnored(string(normRunes[ne.Start : ne.End+1]))
			if neWord != "" {
				wIdx := len(words)
				words = append(words, neWord)
				neWordSpans = append(neWordSpans, iox.NESpan{Type: ne.Type, Start: wIdx, End: wIdx})
			}
		}
		cursor = ne.End + 1
	}
	if cursor < len(normRunes) {
		words = append(words, ws.SegmentChineseText(string(normRunes[cursor:]))...)
	}
	return words, neWordSpans
}

func (ws *WordSegmenter) SegmentHypothesis(
	rawHyp string,
	isWhitespaceLang bool,
	normalizeNumbers bool,
	caseSensitive bool,
) []string {
	norm := PreprocessText(rawHyp, normalizeNumbers, caseSensitive, true)
	if isWhitespaceLang {
		fields := strings.Fields(norm)
		out := make([]string, 0, len(fields))
		for _, f := range fields {
			clean := stripIgnored(f)
			if clean != "" {
				out = append(out, clean)
			}
		}
		return out
	}
	return ws.SegmentChineseText(norm)
}

func segmentWhitespaceRef(
	rawTxt string,
	neLst []iox.NESpan,
	caseSensitive bool,
	minNELen int,
) ([]string, []iox.NESpan) {
	runes := []rune(rawTxt)
	n := len(runes)
	charToWord := make([]int, n)
	for i := range charToWord {
		charToWord[i] = -1
	}

	var words []string
	for i := 0; i < n; {
		if runes[i] == ' ' || runes[i] == '\t' || runes[i] == '\r' || runes[i] == '\n' {
			i++
			continue
		}
		j := i
		for j < n && runes[j] != ' ' && runes[j] != '\t' && runes[j] != '\r' && runes[j] != '\n' {
			j++
		}
		piece := PreprocessText(string(runes[i:j]), false, caseSensitive, true)
		clean := stripIgnored(piece)
		if clean != "" {
			wIdx := len(words)
			words = append(words, clean)
			for k := i; k < j; k++ {
				charToWord[k] = wIdx
			}
		}
		i = j
	}

	projected := make([]iox.NESpan, 0, len(neLst))
	for _, ne := range neLst {
		if ne.End-ne.Start+1 < minNELen {
			continue
		}
		first, last := -1, -1
		for k := ne.Start; k <= ne.End && k < n; k++ {
			if k >= 0 && charToWord[k] >= 0 {
				if first < 0 {
					first = charToWord[k]
				}
				last = charToWord[k]
			}
		}
		if first >= 0 {
			projected = append(projected, iox.NESpan{Type: ne.Type, Start: first, End: last})
		}
	}
	return words, projected
}
