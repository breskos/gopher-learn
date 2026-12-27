package doccheck

import (
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode"
)

const root = "../.."

func needGo(t *testing.T) {
	t.Helper()
	if testing.Short() {
		t.Skip("documentation checks run without -short")
	}
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("needs the go command")
	}
}

// markdown returns the Markdown files of the repository, relative to root.
func markdown(t *testing.T) []string {
	t.Helper()
	var out []string
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() && (d.Name() == "testdata" || d.Name() == "node_modules" || strings.HasPrefix(d.Name(), ".") && p != root || strings.HasPrefix(d.Name(), "_")) {
			return filepath.SkipDir
		}
		if !d.IsDir() && strings.HasSuffix(p, ".md") {
			rel, _ := filepath.Rel(root, p)
			out = append(out, rel)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func read(t *testing.T, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(root, rel))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

var fence = regexp.MustCompile("(?s)```.*?```")

// slug is the anchor GitHub gives a heading.
func slug(h string) string {
	h = strings.ToLower(strings.TrimSpace(h))
	var b strings.Builder
	for _, r := range h {
		switch {
		case r == '`' || r == '*' || r == '_':
		case r == ' ':
			b.WriteRune('-')
		case r == '-' || unicode.IsLetter(r) || unicode.IsDigit(r):
			b.WriteRune(r)
		}
	}
	return b.String()
}

var (
	heading = regexp.MustCompile(`(?m)^#+ (.*)$`)
	link    = regexp.MustCompile(`\]\(([^)\s]+)\)`)
)

func TestLinks(t *testing.T) {
	if testing.Short() {
		t.Skip("documentation checks run without -short")
	}
	files := markdown(t)
	anchors := map[string]map[string]bool{}
	for _, f := range files {
		anchors[f] = map[string]bool{}
		for _, m := range heading.FindAllStringSubmatch(fence.ReplaceAllString(read(t, f), ""), -1) {
			anchors[f][slug(m[1])] = true
		}
	}
	for _, f := range files {
		for _, m := range link.FindAllStringSubmatch(fence.ReplaceAllString(read(t, f), ""), -1) {
			target := m[1]
			if strings.HasPrefix(target, "http") || strings.HasPrefix(target, "mailto:") {
				continue
			}
			path, frag, _ := strings.Cut(target, "#")
			file := f
			if path != "" {
				file = filepath.Clean(filepath.Join(filepath.Dir(f), path))
				if _, err := os.Stat(filepath.Join(root, file)); err != nil {
					t.Errorf("%s: the link %s leads nowhere", f, target)
					continue
				}
			}
			if frag != "" && strings.HasSuffix(file, ".md") && !anchors[file][frag] {
				t.Errorf("%s: the link %s names no heading of %s", f, target, file)
			}
		}
	}
}

// guides returns the files whose Go blocks and references are checked.
func guides(t *testing.T) []string {
	t.Helper()
	var out []string
	for _, f := range markdown(t) {
		if f == "README.md" || strings.HasPrefix(f, "docs"+string(filepath.Separator)) || strings.HasPrefix(f, "examples"+string(filepath.Separator)) {
			out = append(out, f)
		}
	}
	return out
}

// ownPackages returns the importable packages at the top of the module.
func ownPackages(t *testing.T) []string {
	t.Helper()
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() || slices.Contains([]string{"cmd", "examples", "internal", "docs"}, e.Name()) || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		if m, _ := filepath.Glob(filepath.Join(root, e.Name(), "*.go")); len(m) > 0 {
			out = append(out, e.Name())
		}
	}
	return out
}

var std = map[string]string{
	"fmt": "fmt", "context": "context", "time": "time", "os": "os", "math": "math", "rand": "math/rand/v2",
	"log": "log", "errors": "errors", "http": "net/http", "strings": "strings", "slices": "slices", "io": "io",
	"json": "encoding/json", "bytes": "bytes", "sort": "sort", "filepath": "path/filepath", "signal": "os/signal",
	"sync": "sync", "atomic": "sync/atomic", "js": "syscall/js", "csv": "encoding/csv", "bufio": "bufio", "strconv": "strconv",
}

var (
	goBlock  = regexp.MustCompile("(?s)```go\n(.*?)```")
	selector = regexp.MustCompile(`(^|[^\w.])([a-z]\w*)\.[A-Za-z]`)
	topLevel = regexp.MustCompile(`^(func|type|var|const|import) `)
	compiled = regexp.MustCompile(`^(?:\./)?_doccheck/(s\d+)/x\.go:(\d+):\d+: (.*)`)
	// errors that come from a snippet being a part, not from the API
	partial = regexp.MustCompile(`undefined: [a-z_]\w*$|declared and not used|imported and not used|no new variables|is not used|missing return|too many errors|defined and not used`)
)

// snippet turns a Go block into a file of its own package: a block with
// package main as it is, any other one with the imports it uses and its
// statements in a function, so that variables it does not declare remain
// the only errors.
func snippet(b string, own []string) string {
	if strings.Contains(b, "package main") {
		return strings.Replace(b, "package main", "package s", 1)
	}
	var imports []string
	seen := map[string]bool{}
	for _, m := range selector.FindAllStringSubmatch(b, -1) {
		p := m[2]
		if seen[p] {
			continue
		}
		seen[p] = true
		path := ""
		if slices.Contains(own, p) {
			path = "github.com/breskos/gopher-learn/" + p
		} else if s, ok := std[p]; ok {
			path = s
		}
		if path != "" && !strings.Contains(b, `"`+path+`"`) {
			imports = append(imports, fmt.Sprintf("\t%q", path))
		}
	}
	slices.Sort(imports)
	var top, body []string
	in := false
	for _, l := range strings.Split(b, "\n") {
		switch {
		case topLevel.MatchString(l):
			in = true
			top = append(top, l)
		case in && (l == "" || strings.HasPrefix(l, "\t") || strings.HasPrefix(l, " ") || strings.HasPrefix(l, "}") || strings.HasPrefix(l, ")")):
			top = append(top, l)
			if l == "}" || l == ")" {
				in = false
			}
		default:
			in = false
			body = append(body, l)
		}
	}
	return "package s\n\nimport (\n" + strings.Join(imports, "\n") + "\n)\n\n" + strings.Join(top, "\n") +
		"\n\nfunc _() error {\n" + strings.Join(body, "\n") + "\nreturn nil\n}\n"
}

func TestGoBlocks(t *testing.T) {
	needGo(t)
	dir := filepath.Join(root, "_doccheck")
	if err := os.RemoveAll(dir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			t.Error(err)
		}
	})
	own := ownPackages(t)
	where := map[string]string{}
	for _, f := range guides(t) {
		text := read(t, f)
		for _, m := range goBlock.FindAllStringSubmatchIndex(text, -1) {
			name := fmt.Sprintf("s%03d", len(where))
			where[name] = fmt.Sprintf("%s:%d", f, strings.Count(text[:m[0]], "\n")+2)
			if err := os.MkdirAll(filepath.Join(dir, name), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, name, "x.go"), []byte(snippet(text[m[2]:m[3]], own)), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	if len(where) < 50 {
		t.Fatalf("only %d Go blocks found", len(where))
	}
	args := []string{"build", "-gcflags=-e"}
	for name := range where {
		args = append(args, "./_doccheck/"+name) // a pattern with ... skips folders that start with _
	}
	cmd := exec.Command("go", args...)
	cmd.Dir = root
	out, _ := cmd.CombinedOutput()
	for _, l := range strings.Split(string(out), "\n") {
		m := compiled.FindStringSubmatch(l)
		if m == nil {
			if l != "" && !strings.HasPrefix(l, "# ") && !strings.HasPrefix(l, "\t") {
				t.Errorf("go build: %s", l)
			}
			continue
		}
		if partial.MatchString(m[3]) {
			continue
		}
		t.Errorf("the Go block at %s: %s", where[m[1]], m[3])
	}
	t.Logf("%d Go blocks", len(where))
}

var (
	commandLine = regexp.MustCompile("gopher-learn (\\w+)([^`|\\n]*)")
	flagUse     = regexp.MustCompile(`(?:^|\s)-([a-z][\w-]*)`)
	flagHelp    = regexp.MustCompile(`(?m)^\s+-([\w-]+)`)
)

func TestFlags(t *testing.T) {
	needGo(t)
	bin := filepath.Join(t.TempDir(), "gopher-learn")
	build := exec.Command("go", "build", "-o", bin, "./cmd/gopher-learn")
	build.Dir = root
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	flags := map[string]map[string]bool{}
	for _, c := range []string{"train", "auto", "evaluate", "predict", "export", "import", "explain", "serve", "stream", "datasets", "try"} {
		out, _ := exec.Command(bin, c, "-h").CombinedOutput()
		flags[c] = map[string]bool{"h": true}
		for _, m := range flagHelp.FindAllStringSubmatch(string(out), -1) {
			flags[c][m[1]] = true
		}
		if len(flags[c]) < 2 && c != "datasets" {
			t.Fatalf("%s -h lists no flags:\n%s", c, out)
		}
	}
	for f := range flags["auto"] { // try passes every flag on to auto
		flags["try"][f] = true
	}
	files := guides(t)
	files = append(files, "CHANGELOG.md", "ROADMAP.md", filepath.Join("cmd", "gopher-learn", "doc.go"))
	pkgDocs, _ := filepath.Glob(filepath.Join(root, "*", "doc.go"))
	for _, p := range pkgDocs {
		rel, _ := filepath.Rel(root, p)
		files = append(files, rel)
	}
	for _, f := range files {
		text := strings.ReplaceAll(read(t, f), "\\\n", " ")
		for i, line := range strings.Split(text, "\n") {
			for _, m := range commandLine.FindAllStringSubmatch(line, -1) {
				known, ok := flags[m[1]]
				if !ok {
					continue
				}
				for _, fl := range flagUse.FindAllStringSubmatch(m[2], -1) {
					if !known[fl[1]] {
						t.Errorf("%s:%d: gopher-learn %s has no flag -%s", f, i+1, m[1], fl[1])
					}
				}
			}
		}
	}
}

var (
	docType   = regexp.MustCompile(`^type (\w+) `)
	docMethod = regexp.MustCompile(`^func \(\w+ \*?(\w+)\) (\w+)`)
	docField  = regexp.MustCompile(`^\t(\w+(?:, \w+)*) `)
	inCode    = regexp.MustCompile("`([^`]+)`")
	member    = regexp.MustCompile(`(^|[^\w.])([A-Z]\w*)\.([A-Z]\w*)\b`)
)

func TestMembers(t *testing.T) {
	needGo(t)
	members := map[string]map[string]bool{} // type → its fields, methods and constants, of any package
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, p := range ownPackages(t) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			cmd := exec.Command("go", "doc", "-all", "./"+p)
			cmd.Dir = root
			out, err := cmd.Output()
			if err != nil {
				t.Errorf("go doc %s: %v", p, err)
				return
			}
			mu.Lock()
			defer mu.Unlock()
			cur := ""
			for _, l := range strings.Split(string(out), "\n") {
				if m := docType.FindStringSubmatch(l); m != nil {
					cur = m[1]
					if members[cur] == nil {
						members[cur] = map[string]bool{}
					}
					continue
				}
				if m := docMethod.FindStringSubmatch(l); m != nil {
					if members[m[1]] == nil {
						members[m[1]] = map[string]bool{}
					}
					members[m[1]][m[2]] = true
					continue
				}
				if m := docField.FindStringSubmatch(l); m != nil && cur != "" {
					for _, f := range strings.Split(m[1], ", ") {
						members[cur][f] = true
					}
				}
			}
		}()
	}
	wg.Wait()
	for _, f := range guides(t) {
		for i, line := range strings.Split(read(t, f), "\n") {
			for _, code := range inCode.FindAllStringSubmatch(line, -1) {
				for _, m := range member.FindAllStringSubmatch(code[1], -1) {
					if known, ok := members[m[2]]; ok && !known[m[3]] {
						t.Errorf("%s:%d: %s has no member %s", f, i+1, m[2], m[3])
					}
				}
			}
		}
	}
}
