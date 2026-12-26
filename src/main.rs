//! Flip-graph search for matrix multiplication schemes with coefficients -1, 0 and 1.
//!
//! A scheme for (a, b, c) is a list of products u ⊗ v ⊗ w, in the JSON format of
//! https://github.com/dronperminov/FastMatrixMultiplication: `u[r][i*b+k]`, `v[r][k*c+j]`, `w[r][j*a+i]`
//! (w encodes C transposed). The walk repeats three moves:
//!
//! - flip (Kauers and Moosbauer): two products that share a factor up to sign are rewritten as two others
//!   with the same sum;
//! - reduction: two products that share two factors merge into one, or cancel;
//! - plus step (Arai, Ichikawa and Hukushima): after `plus_after` tries without a lower rank, two products
//!   become three, so the walk can leave a dead end. Never more than `max_above` above the best rank.
//!
//! Every coefficient stays in {-1, 0, 1}. The best scheme is checked against the exact tensor before it is written.

use std::collections::HashMap;
use std::time::Instant;

const W: usize = 4; // 256 coefficients per factor at most

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct F {
    p: [u64; W], // where the coefficient is +1
    n: [u64; W], // where it is -1
}

const ZERO: F = F { p: [0; W], n: [0; W] };

impl F {
    fn zero(self) -> bool {
        (0..W).all(|i| self.p[i] | self.n[i] == 0)
    }
    fn neg(self) -> F {
        F { p: self.n, n: self.p }
    }
    /// x + s*y, or None if a coefficient would leave {-1, 0, 1}.
    fn add(self, y: F, s: i8) -> Option<F> {
        let y = if s < 0 { y.neg() } else { y };
        let mut out = ZERO;
        for i in 0..W {
            if self.p[i] & y.p[i] != 0 || self.n[i] & y.n[i] != 0 {
                return None;
            }
            let cancel = (self.p[i] & y.n[i]) | (self.n[i] & y.p[i]);
            out.p[i] = (self.p[i] | y.p[i]) & !cancel;
            out.n[i] = (self.n[i] | y.n[i]) & !cancel;
        }
        Some(out)
    }
    /// The factor up to sign, with its lowest coefficient +1.
    fn norm(self) -> (F, i8) {
        for i in 0..W {
            let all = self.p[i] | self.n[i];
            if all != 0 {
                let low = all & all.wrapping_neg();
                return if self.p[i] & low != 0 { (self, 1) } else { (self.neg(), -1) };
            }
        }
        (self, 1)
    }
    fn get(self, k: usize) -> i64 {
        let (w, b) = (k / 64, k % 64);
        if self.p[w] >> b & 1 == 1 { 1 } else if self.n[w] >> b & 1 == 1 { -1 } else { 0 }
    }
    fn put(&mut self, k: usize, x: i64) {
        let (w, b) = (k / 64, k % 64);
        match x {
            0 => {}
            1 => self.p[w] |= 1 << b,
            -1 => self.n[w] |= 1 << b,
            _ => panic!("coefficient {x} is not -1, 0 or 1"),
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    fn sign(&mut self) -> i8 {
        if self.next() & 1 == 0 { 1 } else { -1 }
    }
}

type Prod = [F; 3];

/// Products with an index from each normalized factor to the products that have it.
struct Scheme {
    dims: [usize; 3],
    prods: Vec<Prod>,
    index: HashMap<(u8, F), Vec<usize>>,
}

impl Scheme {
    fn new(dims: [usize; 3], prods: Vec<Prod>) -> Scheme {
        let mut s = Scheme { dims, prods: Vec::new(), index: HashMap::new() };
        for p in prods {
            if !p.iter().any(|f| f.zero()) {
                s.push(p);
            }
        }
        s
    }
    fn link(&mut self, r: usize) {
        for x in 0..3 {
            let key = (x as u8, self.prods[r][x].norm().0);
            self.index.entry(key).or_default().push(r);
        }
    }
    fn unlink(&mut self, r: usize) {
        for x in 0..3 {
            let key = (x as u8, self.prods[r][x].norm().0);
            let list = self.index.get_mut(&key).expect("indexed");
            let at = list.iter().position(|&q| q == r).expect("in list");
            list.swap_remove(at);
            if list.is_empty() {
                self.index.remove(&key);
            }
        }
    }
    fn push(&mut self, p: Prod) -> usize {
        self.prods.push(p);
        let r = self.prods.len() - 1;
        self.link(r);
        r
    }
    fn remove(&mut self, r: usize) {
        self.unlink(r);
        let last = self.prods.len() - 1;
        if r != last {
            self.unlink(last);
            self.prods.swap(r, last);
            self.prods.pop();
            self.link(r);
        } else {
            self.prods.pop();
        }
    }
    fn set(&mut self, r: usize, p: Prod) {
        self.unlink(r);
        self.prods[r] = p;
        self.link(r);
    }

    /// Merges product r with any product that shares two of its factors, until none does.
    /// Returns the index r ended at, or None if it is gone.
    fn reduce(&mut self, mut r: usize) -> Option<usize> {
        'again: loop {
            for x in 0..3 {
                let key = (x as u8, self.prods[r][x].norm().0);
                let others: Vec<usize> = self.index.get(&key).map(|l| l.clone()).unwrap_or_default();
                for k in others {
                    if k == r {
                        continue;
                    }
                    for y in 0..3 {
                        if y == x {
                            continue;
                        }
                        let z = 3 - x - y;
                        let (a, b) = (self.prods[r], self.prods[k]);
                        let (sx, sy) = (sign_of(a[x], b[x]), sign_of(a[y], b[y]));
                        let (Some(sx), Some(sy)) = (sx, sy) else { continue };
                        // b = (sx a_x) ⊗ (sy a_y) ⊗ b_z = a_x ⊗ a_y ⊗ (sx sy b_z)
                        let Some(sum) = a[z].add(b[z], sx * sy) else { continue };
                        let (hi, lo) = if r > k { (r, k) } else { (k, r) };
                        if sum.zero() {
                            self.remove(hi);
                            self.remove(lo);
                            return None;
                        }
                        let mut p = a;
                        p[z] = sum;
                        self.remove(hi);
                        self.set(lo, p);
                        r = lo;
                        continue 'again;
                    }
                }
            }
            return Some(r);
        }
    }
}

/// s with b == s*a, or None.
fn sign_of(a: F, b: F) -> Option<i8> {
    if a == b {
        Some(1)
    } else if a == b.neg() {
        Some(-1)
    } else {
        None
    }
}

// ---------- JSON ----------

#[derive(serde::Deserialize, serde::Serialize)]
struct Json {
    n: [usize; 3],
    m: usize,
    u: Vec<Vec<i64>>,
    v: Vec<Vec<i64>>,
    w: Vec<Vec<i64>>,
}

fn to_f(xs: &[i64]) -> F {
    assert!(xs.len() <= 64 * W, "a factor has more than 256 coefficients");
    let mut f = ZERO;
    for (i, &x) in xs.iter().enumerate() {
        f.put(i, x);
    }
    f
}
fn from_f(f: F, len: usize) -> Vec<i64> {
    (0..len).map(|i| f.get(i)).collect()
}
fn sizes(d: [usize; 3]) -> [usize; 3] {
    [d[0] * d[1], d[1] * d[2], d[2] * d[0]]
}

fn read(path: &str) -> Scheme {
    let j: Json = serde_json::from_str(&std::fs::read_to_string(path).expect("read scheme")).expect("parse scheme");
    let len = sizes(j.n);
    let prods = (0..j.m)
        .map(|r| {
            assert!(j.u[r].len() == len[0] && j.v[r].len() == len[1] && j.w[r].len() == len[2], "factor sizes do not match n");
            [to_f(&j.u[r]), to_f(&j.v[r]), to_f(&j.w[r])]
        })
        .collect();
    Scheme::new(j.n, prods)
}

fn write(path: &str, dims: [usize; 3], prods: &[Prod]) {
    let len = sizes(dims);
    let j = Json {
        n: dims,
        m: prods.len(),
        u: prods.iter().map(|p| from_f(p[0], len[0])).collect(),
        v: prods.iter().map(|p| from_f(p[1], len[1])).collect(),
        w: prods.iter().map(|p| from_f(p[2], len[2])).collect(),
    };
    std::fs::write(path, serde_json::to_string(&j).unwrap()).expect("write scheme");
}

/// Whether the products sum to the matrix multiplication tensor of dims, exactly.
fn check(dims: [usize; 3], prods: &[Prod]) -> bool {
    let [a, b, c] = dims;
    let bits = |f: F| -> Vec<(usize, i32)> {
        let mut out = Vec::new();
        for w in 0..W {
            for (mask, sg) in [(f.p[w], 1), (f.n[w], -1)] {
                let mut m = mask;
                while m != 0 {
                    out.push((w * 64 + m.trailing_zeros() as usize, sg));
                    m &= m - 1;
                }
            }
        }
        out
    };
    let mut t: HashMap<(usize, usize, usize), i32> = HashMap::new();
    for p in prods {
        let (u, v, w) = (bits(p[0]), bits(p[1]), bits(p[2]));
        for &(i, si) in &u {
            for &(j, sj) in &v {
                for &(k, sk) in &w {
                    *t.entry((i, j, k)).or_insert(0) += si * sj * sk;
                }
            }
        }
    }
    t.retain(|_, x| *x != 0);
    if t.len() != a * b * c {
        return false;
    }
    for i in 0..a {
        for k in 0..b {
            for j in 0..c {
                if t.get(&(i * b + k, k * c + j, j * a + i)) != Some(&1) {
                    return false;
                }
            }
        }
    }
    true
}

// ---------- the walk ----------

struct Opts {
    plus_after: u64,
    max_above: usize,
    seconds: f64,
    steps: u64,
    seed: u64,
}

fn walk(s: &mut Scheme, o: &Opts, out: &str) -> usize {
    let mut rng = Rng(o.seed);
    let mut best = s.prods.len();
    let mut stale = 0u64;
    let start = Instant::now();
    eprintln!("start {best}");
    for step in 0..o.steps {
        if step & 0xFFFF == 0 && start.elapsed().as_secs_f64() > o.seconds {
            break;
        }
        stale += 1;
        if stale > o.plus_after && s.prods.len() < best + o.max_above && s.prods.len() >= 2 {
            plus(s, &mut rng);
            stale = 0;
            continue;
        }
        let i = rng.below(s.prods.len());
        let x = rng.below(3);
        let key = (x as u8, s.prods[i][x].norm().0);
        let list = &s.index[&key];
        if list.len() < 2 {
            continue;
        }
        let j = list[rng.below(list.len())];
        if j == i {
            continue;
        }
        let (pi, pj) = (s.prods[i], s.prods[j]);
        let sgn = sign_of(pi[x], pj[x]).expect("same bucket");
        let (y, z) = if rng.next() & 1 == 0 { ((x + 1) % 3, (x + 2) % 3) } else { ((x + 2) % 3, (x + 1) % 3) };
        let t = rng.sign();
        // Y_i ⊗ Z_i + s Y_j ⊗ Z_j = (Y_i + t Y_j) ⊗ Z_i + Y_j ⊗ (s Z_j − t Z_i)
        let Some(yi) = pi[y].add(pj[y], t) else { continue };
        let sz = if sgn > 0 { pj[z] } else { pj[z].neg() };
        let Some(zj) = sz.add(pi[z], -t) else { continue };
        let mut ni = pi;
        ni[y] = yi;
        let mut nj = pj;
        nj[x] = pi[x];
        nj[z] = zj;
        s.set(i, ni);
        s.set(j, nj);
        let before = s.prods.len();
        // drop products that became zero, then merge
        for r in [i.max(j), i.min(j)] {
            if r < s.prods.len() && s.prods[r].iter().any(|f| f.zero()) {
                s.remove(r);
            }
        }
        let n = s.prods.len();
        for r in [i, j] {
            if r < n && r < s.prods.len() {
                s.reduce(r);
            }
        }
        if s.prods.len() < before {
            stale = 0;
        }
        if s.prods.len() < best {
            if check(s.dims, &s.prods) {
                best = s.prods.len();
                write(out, s.dims, &s.prods);
                eprintln!("{best} after {:.1} s, step {step}", start.elapsed().as_secs_f64());
            } else {
                panic!("a move broke the scheme at step {step}");
            }
        }
    }
    best
}

/// a_i b_i c_i + a_j b_j c_j = (a_i − a_j) b_i c_i + a_j (b_i − b_j) c_i + a_j b_j (c_i + c_j), roles chosen at random.
fn plus(s: &mut Scheme, rng: &mut Rng) {
    for _ in 0..64 {
        let i = rng.below(s.prods.len());
        let j = rng.below(s.prods.len());
        if i == j {
            continue;
        }
        let x = rng.below(3);
        let (y, z) = if rng.next() & 1 == 0 { ((x + 1) % 3, (x + 2) % 3) } else { ((x + 2) % 3, (x + 1) % 3) };
        let (pi, pj) = (s.prods[i], s.prods[j]);
        let (Some(ax), Some(by), Some(cz)) = (pi[x].add(pj[x], -1), pi[y].add(pj[y], -1), pi[z].add(pj[z], 1)) else { continue };
        let mut p1 = pi;
        p1[x] = ax;
        let mut p2 = pj;
        p2[y] = by;
        p2[z] = pi[z];
        let mut p3 = pj;
        p3[z] = cz;
        s.set(i, p1);
        s.set(j, p2);
        s.push(p3);
        let last = s.prods.len() - 1;
        for r in [last, i.max(j), i.min(j)] {
            if r < s.prods.len() && s.prods[r].iter().any(|f| f.zero()) {
                s.remove(r);
            }
        }
        return;
    }
}

/// Deletes index `col` of the third dimension: a column of B and of C. Products that vanish are dropped.
fn project(s: &Scheme, col: usize) -> Scheme {
    let [a, b, c] = s.dims;
    assert!(col < c);
    let keep_v: Vec<usize> = (0..b * c).filter(|q| q % c != col).collect();
    let keep_w: Vec<usize> = (0..c * a).filter(|q| q / a != col).collect();
    let squeeze = |f: F, keep: &[usize]| {
        let mut g = ZERO;
        for (to, &from) in keep.iter().enumerate() {
            g.put(to, f.get(from));
        }
        g
    };
    let prods = s.prods.iter().map(|p| [p[0], squeeze(p[1], &keep_v), squeeze(p[2], &keep_w)]).collect();
    Scheme::new([a, b, c - 1], prods)
}

/// The schoolbook scheme of a×b×c products, to start from.
fn schoolbook(dims: [usize; 3]) -> Scheme {
    let [a, b, c] = dims;
    let mut prods = Vec::new();
    for i in 0..a {
        for k in 0..b {
            for j in 0..c {
                let (mut u, mut v, mut w) = (ZERO, ZERO, ZERO);
                u.put(i * b + k, 1);
                v.put(k * c + j, 1);
                w.put(j * a + i, 1);
                prods.push([u, v, w]);
            }
        }
    }
    Scheme::new(dims, prods)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage:\n  ternary-flip-walk check FILE\n  ternary-flip-walk schoolbook AxBxC --out FILE\n  ternary-flip-walk project --in FILE --col J --out FILE\n  ternary-flip-walk walk --in FILE --out FILE [--plus-after N] [--max-above K] [--seconds T] [--steps S] [--seed X]";
    match args.get(1).map(String::as_str) {
        Some("check") => {
            let s = read(args.get(2).expect(usage));
            let ok = check(s.dims, &s.prods);
            println!("{:?} rank {} {}", s.dims, s.prods.len(), if ok { "correct" } else { "WRONG" });
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("schoolbook") => {
            let d: Vec<usize> = args.get(2).expect(usage).split('x').map(|x| x.parse().unwrap()).collect();
            let s = schoolbook([d[0], d[1], d[2]]);
            write(&arg(&args, "--out").expect(usage), s.dims, &s.prods);
            println!("{:?} rank {}", s.dims, s.prods.len());
        }
        Some("project") => {
            let s = read(&arg(&args, "--in").expect(usage));
            let col: usize = arg(&args, "--col").expect(usage).parse().unwrap();
            let p = project(&s, col);
            assert!(check(p.dims, &p.prods), "projection is not a scheme");
            write(&arg(&args, "--out").expect(usage), p.dims, &p.prods);
            println!("{:?} rank {}", p.dims, p.prods.len());
        }
        Some("walk") => {
            let mut s = read(&arg(&args, "--in").expect(usage));
            assert!(check(s.dims, &s.prods), "the start is not a correct scheme");
            let o = Opts {
                plus_after: arg(&args, "--plus-after").map_or(5000, |x| x.parse().unwrap()),
                max_above: arg(&args, "--max-above").map_or(8, |x| x.parse().unwrap()),
                seconds: arg(&args, "--seconds").map_or(f64::INFINITY, |x| x.parse().unwrap()),
                steps: arg(&args, "--steps").map_or(u64::MAX, |x| x.parse().unwrap()),
                seed: arg(&args, "--seed").map_or(1, |x| x.parse().unwrap()),
            };
            let out = arg(&args, "--out").expect(usage);
            write(&out, s.dims, &s.prods);
            let best = walk(&mut s, &o, &out);
            println!("best {best}");
        }
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(dims: [usize; 3], steps: u64) -> usize {
        let mut s = schoolbook(dims);
        assert!(check(s.dims, &s.prods));
        let out = std::env::temp_dir().join(format!("tfw-{}x{}x{}.json", dims[0], dims[1], dims[2]));
        let o = Opts { plus_after: 5000, max_above: 8, seconds: 60.0, steps, seed: 7 };
        let best = walk(&mut s, &o, out.to_str().unwrap());
        let back = read(out.to_str().unwrap());
        assert!(check(back.dims, &back.prods) && back.prods.len() == best);
        best
    }

    #[test]
    fn strassen_rank_from_schoolbook() {
        assert_eq!(run([2, 2, 2], 2_000_000), 7);
    }

    #[test]
    fn a_wrong_scheme_fails_the_check() {
        let mut s = schoolbook([2, 2, 2]);
        let mut p = s.prods[0];
        p[2] = p[2].neg();
        s.set(0, p);
        assert!(!check(s.dims, &s.prods));
    }

    #[test]
    fn projection_keeps_a_correct_scheme() {
        let s = schoolbook([2, 3, 4]);
        let p = project(&s, 2);
        assert_eq!(p.dims, [2, 3, 3]);
        assert!(check(p.dims, &p.prods) && p.prods.len() == 18);
    }
}
