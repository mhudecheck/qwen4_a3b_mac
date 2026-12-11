"""Fixed synthetic coding workload. Only the prompt field goes to the model."""

from textwrap import dedent

TASKS = {}


def add(language, family, split, name, signature, spec, reference, cases):
    fence = {"python": "python", "javascript": "javascript", "sqlite": "sql"}[language]
    if language == "sqlite":
        prompt = (
            f"SQLite database with {signature}. {spec} Return only one read-only query in a fenced sql block."
        )
    else:
        lang = {"python": "Python", "javascript": "JavaScript"}[language]
        prompt = f"{spec} Implement {signature} in {lang}. Leave the inputs unchanged. Return the complete function in one fenced {fence} block."
    if name in TASKS:
        raise ValueError(f"Duplicate task {name}")
    TASKS[name] = dict(
        id=name,
        language=language,
        family=family,
        split=split,
        prompt=prompt,
        function=signature.split("(")[0] if language != "sqlite" else None,
        schema=signature if language == "sqlite" else None,
        reference=dedent(reference).strip(),
        cases=cases,
    )


def py(f, s, n, sig, p, ref, cs):
    add("python", f, s, n, sig, p, ref, cs)


def js(f, s, n, sig, p, ref, cs):
    add("javascript", f, s, n, sig, p, ref, cs)


def sql(f, s, n, schema, p, ref, cs):
    add("sqlite", f, s, n, schema, p, ref, cs)


train, held = "train", "holdout"

py(
    "prefix-sums",
    train,
    "balanced_indices",
    "balanced_indices(xs)",
    "Return all zero-based indices whose strict-left sum equals their strict-right sum, in ascending order. The integers may be negative.",
    """def balanced_indices(xs):
    rem, left, ans=sum(xs),0,[]
    for i,v in enumerate(xs):
        rem-=v
        if left==rem: ans.append(i)
        left+=v
    return ans""",
    [([[]], []), ([[6]], [0]), ([[0, 0, 0]], [0, 1, 2]), ([[1, 7, 3, 6, 5, 6]], [3]), ([[-2, 3, 1, 0]], [])],
)
py(
    "prefix-sums",
    train,
    "sum_slices",
    "count_slices(xs, target)",
    "A report needs the number of nonempty contiguous slices summing to target. Distinct start/end pairs count separately, including overlapping slices.",
    """def count_slices(xs,target):
    seen={0:1}; total=ans=0
    for v in xs:
        total+=v; ans+=seen.get(total-target,0); seen[total]=seen.get(total,0)+1
    return ans""",
    [([[], 0], 0), ([[0, 0, 0], 0], 6), ([[1, -1, 1], 1], 3), ([[2, 2, 2], 4], 2), ([[-3, 1, -2], -2], 2)],
)
py(
    "priority-queues",
    train,
    "merge_streams",
    "first_scores(streams, k)",
    "Each input stream is already sorted ascending. Merge them, retain duplicates, and return up to k smallest numbers. k is nonnegative; avoid flattening and sorting all streams.",
    """def first_scores(streams,k):
    import heapq
    return list(__import__('itertools').islice(heapq.merge(*streams),k))""",
    [
        ([[], 5], []),
        ([[[], [3]], 0], []),
        ([[[1, 3], [], [1, 2]], 3], [1, 1, 2]),
        ([[[-8, 5], [-2]], 6], [-8, -2, 5]),
        ([[[1, 1], [1]], 3], [1, 1, 1]),
    ],
)
py(
    "priority-queues",
    train,
    "server_assignment",
    "assign_servers(jobs, k)",
    "All integer-duration jobs are waiting in listed order. Assign each to the earliest available of k servers (k >= 1), breaking ties by smallest zero-based server ID. Return the sequence of IDs. A duration may be zero.",
    """def assign_servers(jobs,k):
    import heapq
    free=[(0,i) for i in range(k)]; ans=[]
    for duration in jobs:
        t,i=heapq.heappop(free); ans.append(i); heapq.heappush(free,(t+duration,i))
    return ans""",
    [
        ([[], 2], []),
        ([[0, 0, 4], 3], [0, 0, 0]),
        ([[2, 1, 3, 1, 2], 2], [0, 1, 1, 0, 0]),
        ([[1, 2, 0], 1], [0, 0, 0]),
        ([[1, 1, 1, 1], 3], [0, 1, 2, 0]),
    ],
)
py(
    "dynamic-programming",
    train,
    "exact_steps",
    "min_steps(n, steps)",
    "Reach n from zero with the fewest moves. Each move adds any listed positive integer and may repeat. Return -1 if unreachable; n is nonnegative.",
    """def min_steps(n,steps):
    d=[0]+[n+1]*n
    for i in range(1,n+1):
        d[i]=min([d[i-s]+1 for s in steps if s<=i]+[n+1])
    return d[n] if d[n]<=n else -1""",
    [([0, []], 0), ([7, []], -1), ([6, [1, 3, 4]], 2), ([7, [2, 4]], -1), ([10, [2, 3, 5, 5]], 2)],
)
py(
    "dynamic-programming",
    train,
    "independent_sum",
    "non_adjacent_total(xs)",
    "Choose a subset of nonadjacent positions on a line maximizing the sum. It is valid to choose nothing. Return the maximum only.",
    """def non_adjacent_total(xs):
    prev=best=0
    for x in xs: prev,best=best,max(best,prev+x)
    return best""",
    [([[]], 0), ([[-3, -1]], 0), ([[2, 1, 4, 9]], 11), ([[5, 5, 5]], 10), ([[-2, 8, -4, 9, -2]], 17)],
)
py(
    "byte-layout",
    train,
    "little_words",
    "unpack_words(data)",
    "Read a list of integer bytes as unsigned little-endian 16-bit words. Ignore a final unpaired byte. Return a list of integers.",
    """def unpack_words(data):
    return [data[i]|(data[i+1]<<8) for i in range(0,len(data)-1,2)]""",
    [
        ([[]], []),
        ([[255]], []),
        ([[1, 2, 3]], [513]),
        ([[255, 255, 0, 128]], [65535, 32768]),
        ([[0, 0, 1, 0]], [0, 1]),
    ],
)
py(
    "byte-layout",
    train,
    "bitmap_ids",
    "set_positions(data)",
    "An event bitmap stores bit 0 of the first byte as event 0, bit 7 as event 7, and so on. Return the increasing event indices whose bits are set. The input is a list of bytes.",
    """def set_positions(data):
    return [8*i+j for i,v in enumerate(data) for j in range(8) if v&(1<<j)]""",
    [([[]], []), ([[0, 0]], []), ([[128, 1]], [7, 8]), ([[5, 128]], [0, 2, 15]), ([[255]], list(range(8)))],
)
py(
    "modular-arithmetic",
    held,
    "ratio_normalize",
    "simplify_ratio(a, b)",
    "Reduce an integer ratio to lowest terms with a positive denominator. Return [numerator, denominator]. The denominator is nonzero and a may be zero.",
    """def simplify_ratio(a,b):
    import math
    k=math.gcd(a,b)*(1 if b>0 else -1);return [a//k,b//k]""",
    [([0, -9], [0, 1]), ([15, -35], [-3, 7]), ([-24, -16], [3, 2]), ([1, 7], [1, 7]), ([-2, 1], [-2, 1])],
)
py(
    "modular-arithmetic",
    held,
    "residue_inverse",
    "inverse_mod(a, modulus)",
    "Return the unique integer in [0, modulus) whose product with a is 1 modulo modulus. Return None when no inverse exists. modulus >= 2; a may be negative.",
    """def inverse_mod(a,modulus):
    try:return pow(a,-1,modulus)
    except ValueError:return None""",
    [([3, 7], 5), ([6, 9], None), ([-3, 7], 2), ([0, 2], None), ([11, 12], 11)],
)
py(
    "tree-traversal",
    held,
    "leaf_paths",
    "leaf_paths(tree)",
    "Each node is [label, children] with a string label and ordered child array. Return all root-to-leaf label paths, visiting siblings left to right. None denotes an empty tree.",
    """def leaf_paths(tree):
    if tree is None:return []
    k,kids=tree
    if not kids:return [[k]]
    return [[k]+path for child in kids for path in leaf_paths(child)]""",
    [
        ([None], []),
        ([["", []]], [[""]]),
        ([["r", [["a", []], ["b", [["c", []]]]]]], [["r", "a"], ["r", "b", "c"]]),
        ([["x", [["x", []], ["x", []]]]], [["x", "x"], ["x", "x"]]),
    ],
)
py(
    "tree-traversal",
    held,
    "depth_totals",
    "level_totals(tree)",
    "Each node is [integer_value, children], with ordered children. Return the sum at each depth, beginning with the root. An empty tree is None.",
    """def level_totals(tree):
    level=[tree] if tree is not None else []; ans=[]
    while level:
        ans.append(sum(v for v,_ in level));level=[ch for _,kids in level for ch in kids]
    return ans""",
    [
        ([None], []),
        ([[-4, []]], [-4]),
        ([[2, [[1, []], [-1, [[7, []]]]]]], [2, 0, 7]),
        ([[0, [[0, [[0, []]]]]]], [0, 0, 0]),
    ],
)
js(
    "object-transforms",
    train,
    "union_fields",
    "joinFields(left, right)",
    "For two plain objects with scalar JSON values, return sorted [key,leftValue,rightValue] rows for their union of own enumerable keys. Use null for a missing side. Keys are ASCII.",
    "function joinFields(a,b){return [...new Set([...Object.keys(a),...Object.keys(b)])].sort().map(k=>[k,Object.hasOwn(a,k)?a[k]:null,Object.hasOwn(b,k)?b[k]:null]);}",
    [
        ([{}, {}], []),
        ([{"b": 0}, {"a": False}], [["a", None, False], ["b", 0, None]]),
        ([{"x": ""}, {"x": 1}], [["x", "", 1]]),
        ([{"toString": 4}, {"a": 2}], [["a", None, 2], ["toString", 4, None]]),
    ],
)
js(
    "object-transforms",
    train,
    "changed_keys",
    "changedKeys(before, after)",
    "Two plain objects store scalar JSON values. Return ASCII-sorted keys that were inserted, removed, or changed value (with strict value equality). A missing key differs from a present null.",
    "function changedKeys(a,b){return Array.from(new Set([...Object.keys(a),...Object.keys(b)])).sort().filter(k=>Object.hasOwn(a,k)!==Object.hasOwn(b,k)||a[k]!==b[k]);}",
    [
        ([{}, {}], []),
        ([{"q": None}, {}], ["q"]),
        ([{"b": 0, "a": 2}, {"b": False, "a": 2, "c": ""}], ["b", "c"]),
        ([{"toString": True}, {"toString": True}], []),
    ],
)
js(
    "text-scanners",
    train,
    "escaped_fields",
    "splitEscaped(text)",
    "Split a string on unescaped ASCII commas. A backslash quotes the following character, and a trailing backslash is literal. Preserve empty fields, including for empty input.",
    r"""function splitEscaped(s){let fields=[''],esc=false;for(const c of s){if(esc){fields[fields.length-1]+=c;esc=false;}else if(c==='\\')esc=true;else if(c===',')fields.push('');else fields[fields.length-1]+=c;}if(esc)fields[fields.length-1]+='\\';return fields;}""",
    [
        ([""], [""]),
        ([",,"], ["", "", ""]),
        ([r"a\,b,c"], ["a,b", "c"]),
        (["a" + "\\"], ["a" + "\\"]),
        ([r"x\\,y"], ["x" + "\\", "y"]),
    ],
)
js(
    "text-scanners",
    train,
    "decimal_spans",
    "decimalSpans(text)",
    "Input contains only ASCII characters. Find maximal runs of digits 0–9; return [start,endExclusive,digits] triples in input order. Keep leading zeros.",
    "function decimalSpans(s){return Array.from(s.matchAll(/[0-9]+/g),m=>[m.index,m.index+m[0].length,m[0]]);}",
    [
        ([""], []),
        (["abc"], []),
        (["x00-3!"], [[1, 3, "00"], [4, 5, "3"]]),
        (["123"], [[0, 3, "123"]]),
        (["1  1"], [[0, 1, "1"], [3, 4, "1"]]),
    ],
)
js(
    "circular-indexing",
    train,
    "rotate_samples",
    "rotateSamples(values, shift)",
    "A positive integer shift rotates a sequence to the right, a negative shift to the left. Return the resulting copy. Handle empty arrays and shifts larger than the length.",
    "function rotateSamples(a,s){if(!a.length)return [];const k=(s%a.length+a.length)%a.length;return a.slice(a.length-k).concat(a.slice(0,a.length-k));}",
    [
        ([[], 32], []),
        ([[1, 2, 3], 1], [3, 1, 2]),
        ([[0, 1, 2], -4], [1, 2, 0]),
        ([[4, 8], 4], [4, 8]),
        ([["x"], -1], ["x"]),
    ],
)
js(
    "circular-indexing",
    train,
    "ring_steps",
    "ringSteps(size, start, end)",
    "On a ring of size >=1, increasing the index by one is a forward step. Given valid start and end indices return the shortest signed displacement; choose positive on an exact tie.",
    "function ringSteps(n,a,b){const f=(b-a+n)%n;return 2*f<=n?f:f-n;}",
    [([1, 0, 0], 0), ([8, 7, 0], 1), ([8, 0, 7], -1), ([8, 5, 1], 4), ([7, 1, 5], -3)],
)
js(
    "event-machines",
    train,
    "door_state",
    "doorState(events)",
    "A door starts closed and unlocked. OPEN works only while unlocked, CLOSE always closes, LOCK works only while closed, and UNLOCK always unlocks. Other events have no effect. Return [isOpen,isLocked].",
    "function doorState(es){let o=false,l=false;for(const e of es){if(e==='OPEN'&&!l)o=true;else if(e==='CLOSE')o=false;else if(e==='LOCK'&&!o)l=true;else if(e==='UNLOCK')l=false;}return [o,l];}",
    [
        ([[]], [False, False]),
        ([["LOCK", "OPEN"]], [False, True]),
        ([["OPEN", "LOCK"]], [True, False]),
        ([["OPEN", "CLOSE", "LOCK", "UNLOCK", "OPEN"]], [True, False]),
        ([["WHAT", "CLOSE"]], [False, False]),
    ],
)
js(
    "event-machines",
    train,
    "undo_stack",
    "applyEdits(events)",
    "Start with empty text. An event ['add',s] appends s as one operation (including empty strings); ['undo'] removes the most recent remaining add, if any. Return the final text.",
    "function applyEdits(es){const a=[];for(const e of es){if(e[0]==='add')a.push(e[1]);else a.pop();}return a.join('');}",
    [
        ([[]], ""),
        ([[["undo"], ["add", "ab"], ["add", ""], ["undo"]]], "ab"),
        ([[["add", "ab"], ["add", "cd"], ["undo"], ["add", "x"]]], "abx"),
        ([[["add", "a"], ["undo"], ["undo"]]], ""),
    ],
)
js(
    "utc-calendar",
    held,
    "day_difference",
    "dayDifference(start, end)",
    "Given valid ISO dates YYYY-MM-DD in years 2000–2099, return signed whole calendar days from start to end. Use UTC so daylight-saving changes never affect the answer.",
    "function dayDifference(a,b){return (Date.parse(b+'T00:00:00Z')-Date.parse(a+'T00:00:00Z'))/86400000;}",
    [
        (["2024-02-28", "2024-03-01"], 2),
        (["2023-02-28", "2023-03-01"], 1),
        (["2021-03-15", "2021-03-13"], -2),
        (["2000-01-01", "2000-01-01"], 0),
    ],
)
js(
    "utc-calendar",
    held,
    "weekday_number",
    "nthWeekday(year, month, weekday, n)",
    "Return the day-of-month of the nth weekday in a specified month, or null if absent. Months and n are one-based; weekday is 0=Sunday through 6=Saturday. Years are 2000–2099.",
    "function nthWeekday(y,m,w,n){let d=1+(w-new Date(Date.UTC(y,m-1,1)).getUTCDay()+7)%7+7*(n-1);return d<=new Date(Date.UTC(y,m,0)).getUTCDate()?d:null;}",
    [
        ([2024, 2, 4, 5], 29),
        ([2023, 2, 3, 5], None),
        ([2021, 8, 0, 1], 1),
        ([2000, 1, 6, 1], 1),
        ([2022, 12, 0, 4], 25),
    ],
)
js(
    "planar-geometry",
    held,
    "polygon_area",
    "polygonArea(points)",
    "Compute the ordinary nonnegative area of a simple polygon given its vertices in boundary order as [x,y] pairs. Close the last edge to the first. Return zero for fewer than three points.",
    "function polygonArea(p){let s=0;for(let i=0;i<p.length;i++){let a=p[i],b=p[(i+1)%p.length];s+=a[0]*b[1]-a[1]*b[0];}return Math.abs(s)/2;}",
    [
        ([[]], 0),
        ([[[0, 0], [1, 1]]], 0),
        ([[[1, 1], [1, 3], [4, 1]]], 3),
        ([[[0, 0], [1, 0], [0, 1]]], 0.5),
        ([[[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]]], 5),
    ],
)
js(
    "planar-geometry",
    held,
    "box_relation",
    "pointRelation(rect, point)",
    "An axis-aligned rectangle uses [xmin,ymin,xmax,ymax] with nondecreasing bounds. Classify [x,y] as 'outside', 'boundary', or 'inside'. A point on a degenerate rectangle is on its boundary.",
    "function pointRelation([a,b,c,d],[x,y]){return x<a||x>c||y<b||y>d?'outside':x===a||x===c||y===b||y===d?'boundary':'inside';}",
    [
        ([[0, 0, 2, 2], [1, 1]], "inside"),
        ([[0, 0, 2, 2], [2, 1]], "boundary"),
        ([[0, 0, 2, 2], [2, 3]], "outside"),
        ([[1, 1, 1, 1], [1, 1]], "boundary"),
        ([[-4, -5, 1, 2], [-5, -6]], "outside"),
    ],
)
sql(
    "group-arithmetic",
    train,
    "net_sales",
    "sales(shop TEXT, amount INTEGER)",
    "List shop and net amount for shops with a strictly positive sum of non-NULL amounts; omit all other shops. Sort by net descending, then shop ascending.",
    "SELECT shop,SUM(amount) FROM sales GROUP BY shop HAVING SUM(amount)>0 ORDER BY 2 DESC,1",
    [
        (
            {"sales": [("z", 1), ("a", 5), ("z", 4), ("b", -1), ("w", None), ("c", 1), ("c", -1)]},
            [["a", 5], ["z", 5]],
        ),
        ({"sales": [("a", 2), ("x", 9), ("a", None), ("b", 8)]}, [["x", 9], ["b", 8], ["a", 2]]),
    ],
)
sql(
    "group-arithmetic",
    train,
    "spread_by_line",
    "samples(line TEXT, v INTEGER)",
    "For each line with at least two non-NULL sample rows, return line and max(v)-min(v). Repeated values count as separate samples. Sort by line ascending.",
    "SELECT line,MAX(v)-MIN(v) FROM samples GROUP BY line HAVING COUNT(v)>=2 ORDER BY line",
    [
        ({"samples": [("b", 3), ("a", -2), ("b", 3), ("a", 7), ("c", None), ("c", 2)]}, [["a", 9], ["b", 0]]),
        ({"samples": [("x", None), ("x", None), ("z", -8), ("z", -3), ("z", None)]}, [["z", 5]]),
    ],
)
sql(
    "latest-per-key",
    train,
    "current_status",
    "status_log(id INTEGER PRIMARY KEY, account TEXT, tick INTEGER, state TEXT)",
    "Return account and the state of its latest row. Largest tick wins; break a tied tick by largest id. Order by account ascending.",
    "SELECT account,state FROM (SELECT *,ROW_NUMBER() OVER(PARTITION BY account ORDER BY tick DESC,id DESC) AS rn FROM status_log) WHERE rn=1 ORDER BY account",
    [
        (
            {"status_log": [(3, "b", 2, "on"), (2, "a", 1, "on"), (5, "a", 1, "off"), (7, "a", 0, "bad")]},
            [["a", "off"], ["b", "on"]],
        ),
        (
            {"status_log": [(1, "z", -2, "a"), (9, "z", -4, "b"), (6, "q", 0, None)]},
            [["q", None], ["z", "a"]],
        ),
    ],
)
sql(
    "latest-per-key",
    train,
    "previous_revision",
    "edits(id INTEGER PRIMARY KEY, doc TEXT, rev INTEGER)",
    "For each document having at least two distinct revision values, return doc and its second-largest distinct revision. Sort by doc. Revisions are non-NULL integers.",
    "SELECT doc,rev FROM (SELECT doc,rev,DENSE_RANK() OVER(PARTITION BY doc ORDER BY rev DESC) AS r FROM (SELECT DISTINCT doc,rev FROM edits)) WHERE r=2 ORDER BY doc",
    [
        ({"edits": [(1, "a", 3), (2, "a", 3), (3, "a", 1), (4, "a", 2), (5, "b", 7)]}, [["a", 2]]),
        (
            {"edits": [(1, "z", 0), (2, "z", -7), (3, "q", 3), (4, "q", 2), (5, "q", 2)]},
            [["q", 2], ["z", -7]],
        ),
    ],
)
sql(
    "conditional-pivot",
    train,
    "count_outcomes",
    "jobs(team TEXT, result TEXT)",
    "Return each team, its count of rows whose result is 'ok', and its count whose result is 'fail'. Unknown and NULL results count in neither column; keep teams that have zero of both. Order by team.",
    "SELECT team,SUM(CASE WHEN result='ok' THEN 1 ELSE 0 END),SUM(CASE WHEN result='fail' THEN 1 ELSE 0 END) FROM jobs GROUP BY team ORDER BY team",
    [
        (
            {"jobs": [("b", "skip"), ("a", "fail"), ("a", "ok"), ("a", "ok"), ("b", None)]},
            [["a", 2, 1], ["b", 0, 0]],
        ),
        ({"jobs": [("z", "OK"), ("c", "fail"), ("c", "fail"), ("z", "ok")]}, [["c", 0, 2], ["z", 1, 0]]),
    ],
)
sql(
    "conditional-pivot",
    train,
    "annual_change",
    "ledger(dept TEXT, yr INTEGER, value INTEGER)",
    "For each department appearing anywhere, return dept and sum(value for 2025) minus sum(value for 2024). Treat missing and NULL amounts as zero; ignore other years. Order by dept.",
    "SELECT dept,SUM(CASE yr WHEN 2025 THEN COALESCE(value,0) WHEN 2024 THEN -COALESCE(value,0) ELSE 0 END) FROM ledger GROUP BY dept ORDER BY dept",
    [
        (
            {"ledger": [("b", 2023, 80), ("a", 2024, 4), ("a", 2025, 2), ("a", 2025, 5), ("c", 2025, None)]},
            [["a", 3], ["b", 0], ["c", 0]],
        ),
        ({"ledger": [("a", 2024, -5), ("z", 2026, 100), ("z", 2025, -3)]}, [["a", 5], ["z", -3]]),
    ],
)
sql(
    "adjacent-observations",
    train,
    "price_drops",
    "prices(id INTEGER PRIMARY KEY, item TEXT, cents INTEGER)",
    "Within each item in ascending id order, list rows whose cents value is lower than that item's immediately previous value. Amounts are non-NULL. Return id and positive drop size, ordered by id.",
    "SELECT id,prev-cents FROM (SELECT *,LAG(cents) OVER(PARTITION BY item ORDER BY id) prev FROM prices) WHERE cents<prev ORDER BY id",
    [
        ({"prices": [(3, "b", 1), (1, "a", 10), (2, "a", 8), (5, "a", 9), (6, "b", -2)]}, [[2, 2], [6, 3]]),
        ({"prices": [(1, "q", 1), (2, "q", 1), (3, "q", 0), (4, "q", -1), (5, "x", -4)]}, [[3, 1], [4, 1]]),
    ],
)
sql(
    "adjacent-observations",
    train,
    "first_or_change",
    "events(id INTEGER PRIMARY KEY, device TEXT, state TEXT)",
    "List id, device and state for the first event of each device and whenever its state differs from that device's preceding event by id. NULL equals NULL. Order the output by id.",
    "SELECT id,device,state FROM (SELECT *,ROW_NUMBER() OVER(PARTITION BY device ORDER BY id) rn,LAG(state) OVER(PARTITION BY device ORDER BY id) prev FROM events) WHERE rn=1 OR state IS NOT prev ORDER BY id",
    [
        (
            {
                "events": [
                    (1, "a", None),
                    (2, "a", None),
                    (3, "b", "x"),
                    (4, "a", "x"),
                    (5, "b", "x"),
                    (6, "a", None),
                ]
            },
            [[1, "a", None], [3, "b", "x"], [4, "a", "x"], [6, "a", None]],
        ),
        (
            {"events": [(8, "d", "x"), (9, "d", "y"), (10, "d", "y"), (11, "z", None)]},
            [[8, "d", "x"], [9, "d", "y"], [11, "z", None]],
        ),
    ],
)
sql(
    "relational-division",
    held,
    "required_skills",
    "people(name TEXT PRIMARY KEY); skills(name TEXT, skill TEXT); required(skill TEXT)",
    "Return each person's name if they possess every required skill, sorted by name. Duplicates and extra skills have no effect; no requirements means every person qualifies. All fields are non-NULL.",
    "SELECT p.name FROM people p WHERE NOT EXISTS(SELECT 1 FROM required r WHERE NOT EXISTS(SELECT 1 FROM skills s WHERE s.name=p.name AND s.skill=r.skill)) ORDER BY p.name",
    [
        (
            {
                "people": [("a",), ("b",), ("c",)],
                "skills": [("a", "x"), ("a", "y"), ("a", "z"), ("b", "x"), ("b", "x"), ("ghost", "y")],
                "required": [("x",), ("y",), ("x",)],
            },
            [["a"]],
        ),
        ({"people": [("z",), ("a",)], "skills": [], "required": []}, [["a"], ["z"]]),
        ({"people": [("q",)], "required": [("x",)]}, []),
    ],
)
sql(
    "relational-division",
    held,
    "exact_tags",
    "items(id INTEGER PRIMARY KEY); tags(id INTEGER, tag TEXT); target(tag TEXT)",
    "List item IDs whose set of tags equals the set of target tags exactly, in ID order. Duplicates do not matter. Empty tag sets must compare correctly. Fields are non-NULL.",
    "SELECT i.id FROM items i WHERE NOT EXISTS(SELECT tag FROM target EXCEPT SELECT tag FROM tags WHERE id=i.id) AND NOT EXISTS(SELECT tag FROM tags WHERE id=i.id EXCEPT SELECT tag FROM target) ORDER BY i.id",
    [
        (
            {
                "items": [(1,), (2,), (3,), (4,)],
                "tags": [(1, "a"), (1, "b"), (2, "a"), (2, "b"), (2, "c"), (3, "b"), (3, "b")],
                "target": [("a",), ("b",), ("a",)],
            },
            [[1]],
        ),
        ({"items": [(5,), (2,), (4,)], "tags": [(2, "other")], "target": []}, [[4], [5]]),
    ],
)
sql(
    "recursive-sql",
    held,
    "expand_bands",
    "bands(id INTEGER PRIMARY KEY, lo INTEGER, hi INTEGER)",
    "Emit one (id,n) row for every integer from lo through hi inclusive for each band. A reversed band contributes nothing. Sort by id then n. Bounds are non-NULL and each interval spans at most 40 numbers.",
    "WITH RECURSIVE x(id,n,hi) AS (SELECT id,lo,hi FROM bands WHERE lo<=hi UNION ALL SELECT id,n+1,hi FROM x WHERE n<hi) SELECT id,n FROM x ORDER BY id,n",
    [
        ({"bands": [(2, -1, 1), (1, 8, 8), (3, 4, 3)]}, [[1, 8], [2, -1], [2, 0], [2, 1]]),
        ({"bands": [(7, 2, 3), (5, 3, 4)]}, [[5, 3], [5, 4], [7, 2], [7, 3]]),
    ],
)
sql(
    "recursive-sql",
    held,
    "ancestor_depth",
    "staff(id INTEGER PRIMARY KEY, manager INTEGER)",
    "Return each employee's id and number of managers on the chain to the root, ordered by id. A root's manager is NULL. All non-NULL managers exist and the forest is acyclic.",
    "WITH RECURSIVE h(id,d) AS (SELECT id,0 FROM staff WHERE manager IS NULL UNION ALL SELECT s.id,h.d+1 FROM staff s JOIN h ON s.manager=h.id) SELECT id,d FROM h ORDER BY id",
    [
        ({"staff": [(9, None), (1, 9), (5, 1), (3, None), (7, 1)]}, [[1, 1], [3, 0], [5, 2], [7, 2], [9, 0]]),
        ({"staff": [(1, 2), (3, 4), (4, None), (2, 3)]}, [[1, 3], [2, 2], [3, 1], [4, 0]]),
    ],
)
