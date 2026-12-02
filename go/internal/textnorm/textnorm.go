package textnorm

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"bench-context-asr/internal/iox"
)

var (
	cnDigits     = []rune("零一二三四五六七八九")
	cnSmallUnits = []string{"", "十", "百", "千"}
	cnLargeUnits = []string{"", "万", "亿", "兆"}

	percentRe   = regexp.MustCompile(`(\d+(?:\.\d+)?)%`)
	yearRe      = regexp.MustCompile(`((?:19|20)\d{2})年`)
	shortYearRe = regexp.MustCompile(`(^|[^\d])(0\d)年`)
	decimalRe   = regexp.MustCompile(`(\d+)\.(\d+)`)
	intRe       = regexp.MustCompile(`\d+`)

	extraPuncts = map[rune]struct{}{
		'!': {}, ',': {}, '?': {}, '.': {}, ';': {}, ':': {}, '\'': {}, '"': {},
		'-': {}, '_': {}, '(': {}, ')': {}, '[': {}, ']': {}, '{': {}, '}': {},
		'/': {}, '\\': {}, '、': {}, '。': {}, '！': {}, '，': {}, '；': {}, '？': {},
		'：': {}, '「': {}, '」': {}, '︰': {}, '『': {}, '』': {}, '《': {}, '》': {},
		'“': {}, '”': {}, '‘': {}, '’': {}, '（': {}, '）': {}, '【': {}, '】': {},
		'—': {}, '…': {}, '·': {}, '～': {}, '~': {},
	}
)

// DigitsToCNVerbatim converts ASCII digits verbatim (e.g. "2022" -> "二零二二").
func DigitsToCNVerbatim(digits string) string {
	var b strings.Builder
	b.Grow(len(digits) * 3)
	for i := 0; i < len(digits); i++ {
		d := digits[i]
		if d >= '0' && d <= '9' {
			b.WriteRune(cnDigits[d-'0'])
		}
	}
	return b.String()
}

// IntToCNCardinal converts a non-negative integer to spoken Mandarin Chinese.
func IntToCNCardinal(n int64) string {
	if n == 0 {
		return "零"
	}
	if n < 0 {
		return "负" + IntToCNCardinal(-n)
	}

	sectionToCN := func(sec int64) string {
		var pieces []string
		zeroPending := false
		unitIdx := 0
		for sec > 0 {
			digit := sec % 10
			if digit == 0 {
				if len(pieces) > 0 {
					zeroPending = true
				}
			} else {
				if zeroPending {
					pieces = append(pieces, "零")
					zeroPending = false
				}
				if cnSmallUnits[unitIdx] != "" {
					pieces = append(pieces, cnSmallUnits[unitIdx])
				}
				pieces = append(pieces, string(cnDigits[digit]))
			}
			sec /= 10
			unitIdx++
		}
		var sb strings.Builder
		for i := len(pieces) - 1; i >= 0; i-- {
			sb.WriteString(pieces[i])
		}
		return sb.String()
	}

	var parts []string
	largeIdx := 0
	needZeroBetween := false
	rem := n
	for rem > 0 {
		sec := rem % 10000
		if sec == 0 {
			if len(parts) > 0 {
				needZeroBetween = true
			}
		} else {
			s := sectionToCN(sec)
			if largeIdx < len(cnLargeUnits) {
				s += cnLargeUnits[largeIdx]
			}
			if needZeroBetween {
				parts = append(parts, "零")
				needZeroBetween = false
			}
			parts = append(parts, s)
			if sec < 1000 && rem >= 10000 {
				needZeroBetween = true
			}
		}
		rem /= 10000
		largeIdx++
	}

	var sb strings.Builder
	for i := len(parts) - 1; i >= 0; i-- {
		sb.WriteString(parts[i])
	}
	res := sb.String()
	if strings.HasPrefix(res, "一十") {
		res = strings.TrimPrefix(res, "一")
	}
	return res
}

// NormalizeChineseNumbers converts Arabic numerals/percentages/years/decimals to Mandarin spoken form.
func NormalizeChineseNumbers(text string) string {
	hasDigit := false
	for i := 0; i < len(text); i++ {
		if text[i] >= '0' && text[i] <= '9' {
			hasDigit = true
			break
		}
	}
	if !hasDigit {
		return text
	}

	out := percentRe.ReplaceAllStringFunc(text, func(match string) string {
		raw := match[:len(match)-1]
		if idx := strings.IndexByte(raw, '.'); idx >= 0 {
			ip, _ := strconv.ParseInt(raw[:idx], 10, 64)
			return "百分之" + IntToCNCardinal(ip) + "点" + DigitsToCNVerbatim(raw[idx+1:])
		}
		ip, _ := strconv.ParseInt(raw, 10, 64)
		return "百分之" + IntToCNCardinal(ip)
	})

	out = yearRe.ReplaceAllStringFunc(out, func(match string) string {
		// match is "2022年"
		return DigitsToCNVerbatim(match[:4]) + "年"
	})

	out = shortYearRe.ReplaceAllStringFunc(out, func(match string) string {
		sub := shortYearRe.FindStringSubmatch(match)
		return sub[1] + DigitsToCNVerbatim(sub[2]) + "年"
	})

	out = decimalRe.ReplaceAllStringFunc(out, func(match string) string {
		idx := strings.IndexByte(match, '.')
		ip, _ := strconv.ParseInt(match[:idx], 10, 64)
		return IntToCNCardinal(ip) + "点" + DigitsToCNVerbatim(match[idx+1:])
	})

	out = intRe.ReplaceAllStringFunc(out, func(raw string) string {
		if (len(raw) > 1 && raw[0] == '0') || len(raw) > 12 {
			return DigitsToCNVerbatim(raw)
		}
		v, err := strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return DigitsToCNVerbatim(raw)
		}
		return IntToCNCardinal(v)
	})

	return out
}

func NormalizeWidthRune(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		return r - 0xFEE0
	}
	return r
}

func IsIgnoredRune(r rune) bool {
	if r == ' ' || r == '\t' || r == '\r' || r == '\n' || r == '\u3000' || r == '\u00a0' {
		return true
	}
	if _, ok := extraPuncts[r]; ok {
		return true
	}
	if unicode.IsPunct(r) || unicode.IsSpace(r) || unicode.IsControl(r) {
		return true
	}
	if unicode.In(r, unicode.Zs, unicode.Zl, unicode.Zp, unicode.Cc, unicode.Cf) {
		return true
	}
	return false
}

// StripAngleTags mirrors `stripoff_tags` in CopyNE/tools/compute-wer.py.
func StripAngleTags(s string) string {
	if !strings.ContainsRune(s, '<') {
		return s
	}
	runes := []rune(s)
	out := make([]rune, 0, len(runes))
	for i := 0; i < len(runes); {
		if runes[i] == '<' {
			for i < len(runes) && runes[i] != '>' {
				i++
			}
			i++
		} else {
			out = append(out, runes[i])
			i++
		}
	}
	return string(out)
}

func PreprocessText(text string, normalizeNumbers, caseSensitive, removeTags bool) string {
	var sb strings.Builder
	sb.Grow(len(text))
	for _, r := range text {
		sb.WriteRune(NormalizeWidthRune(r))
	}
	s := sb.String()
	if removeTags {
		s = StripAngleTags(s)
	}
	if normalizeNumbers {
		s = NormalizeChineseNumbers(s)
	}
	if !caseSensitive {
		s = strings.ToUpper(s)
	}
	return s
}

// CharacterizeTokens matches CopyNE/tools/compute-wer.py (`characterize` + `normalize`).
func CharacterizeTokens(text string, normalizeNumbers, caseSensitive, removeTags bool) []string {
	s := PreprocessText(text, normalizeNumbers, caseSensitive, removeTags)
	runes := []rune(s)
	tokens := make([]string, 0, len(runes))
	for i := 0; i < len(runes); {
		r := runes[i]
		if IsIgnoredRune(r) {
			i++
			continue
		}
		if unicode.Is(unicode.Lo, r) {
			tokens = append(tokens, string(r))
			i++
		} else {
			j := i + 1
			for j < len(runes) {
				rj := runes[j]
				if rj >= 128 || IsIgnoredRune(rj) {
					break
				}
				j++
			}
			tok := string(runes[i:j])
			if tok != "" {
				tokens = append(tokens, tok)
			}
			i = j
		}
	}
	return tokens
}

// CharacterizeReferenceWithSpans tokenizes reference `txt` and projects rune-level `ne_lst` spans.
func CharacterizeReferenceWithSpans(
	rawTxt string,
	neLst []iox.NESpan,
	caseSensitive bool,
	minNELen int,
) ([]string, []iox.NESpan, error) {
	runes := []rune(rawTxt)
	n := len(runes)
	charToTok := make([]int, n)
	for i := range charToTok {
		charToTok[i] = -1
	}

	tokens := make([]string, 0, n)
	for i := 0; i < n; {
		r := NormalizeWidthRune(runes[i])
		if IsIgnoredRune(r) {
			i++
			continue
		}
		if unicode.Is(unicode.Lo, r) {
			tok := string(r)
			if !caseSensitive {
				tok = strings.ToUpper(tok)
			}
			idx := len(tokens)
			tokens = append(tokens, tok)
			charToTok[i] = idx
			i++
		} else {
			j := i + 1
			buf := []rune{r}
			for j < n {
				rj := NormalizeWidthRune(runes[j])
				if rj >= 128 || IsIgnoredRune(rj) {
					break
				}
				buf = append(buf, rj)
				j++
			}
			tok := string(buf)
			if !caseSensitive {
				tok = strings.ToUpper(tok)
			}
			idx := len(tokens)
			tokens = append(tokens, tok)
			for k := i; k < j; k++ {
				charToTok[k] = idx
			}
			i = j
		}
	}

	projected := make([]iox.NESpan, 0, len(neLst))
	for _, ne := range neLst {
		if ne.End-ne.Start+1 < minNELen {
			continue
		}
		if ne.Start < 0 || ne.End >= n || ne.Start > ne.End {
			return nil, nil, fmt.Errorf("out-of-bounds NE span [%s,%d,%d] for txt len %d: %q", ne.Type, ne.Start, ne.End, n, rawTxt)
		}
		firstTok, lastTok := -1, -1
		for k := ne.Start; k <= ne.End; k++ {
			if charToTok[k] >= 0 {
				if firstTok < 0 {
					firstTok = charToTok[k]
				}
				lastTok = charToTok[k]
			}
		}
		if firstTok >= 0 {
			projected = append(projected, iox.NESpan{Type: ne.Type, Start: firstTok, End: lastTok})
		}
	}
	return tokens, projected, nil
}
