//! veriphy-kernel-rs: Second independent certificate verifier for `veriphy.cert.v1`.
//!
//! Independently re-verifies canonical JSON certificates produced by veriphy:
//!   - `cert-arith`: exact BigRational CHSH Fin(16), Eberhard/CH Fin(81),
//!     test supermartingale e-variables, Q(sqrt(d)) Non-Commutative SOS (Tsirelson!),
//!     and operating-point Omega box discharge.
//!   - `lean4`: canonical statement SHA-256 check + strict `sorryAx` / axiom audit.
//!   - `phys-lite`: locality-filter congruence (`ae` rejected under `Deriv`),
//!     Dist monad enforcement (`raw_sample` rejected), grounding linter,
//!     conservative acyclic definitions, and ArithStep/Morphism dispatch.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};
use std::str::FromStr;

fn parse_rat(v: &Value) -> Result<BigRational, String> {
    if let Some(i) = v.as_i64() {
        return Ok(BigRational::from_integer(BigInt::from(i)));
    }
    if let Some(s) = v.as_str() {
        return parse_rat_str(s);
    }
    if let Some(obj) = v.as_object() {
        if let Some(rs) = obj.get("__rat__").and_then(|x| x.as_str()) {
            return parse_rat_str(rs);
        }
    }
    Err(format!("Expected exact rational, got {v}"))
}

fn parse_rat_str(s: &str) -> Result<BigRational, String> {
    let t = s.trim();
    if let Some((num_s, den_s)) = t.split_once('/') {
        let num = BigInt::from_str(num_s.trim()).map_err(|e| format!("Bad numerator '{num_s}': {e}"))?;
        let den = BigInt::from_str(den_s.trim()).map_err(|e| format!("Bad denominator '{den_s}': {e}"))?;
        if den.is_zero() {
            return Err("Zero denominator in rational".to_string());
        }
        Ok(BigRational::new(num, den))
    } else {
        let num = BigInt::from_str(t).map_err(|e| format!("Bad integer '{t}': {e}"))?;
        Ok(BigRational::from_integer(num))
    }
}

fn canonical_json_str(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap(),
        Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(canonical_json_str).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut sorted: BTreeMap<&str, &Value> = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k.as_str(), val);
            }
            let parts: Vec<String> = sorted
                .into_iter()
                .map(|(k, val)| format!("{}:{}", serde_json::to_string(k).unwrap(), canonical_json_str(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn canonical_sha256(v: &Value) -> String {
    let mut hasher = Sha256::new();
    hasher.update(canonical_json_str(v).as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// cert-arith Independent Verifiers (Exact BigRational)
// ---------------------------------------------------------------------------

fn verify_chsh_fin16(payload: &Value) -> Result<Value, String> {
    let tau = payload.get("tau").map(parse_rat).transpose()?.unwrap_or_else(BigRational::zero);
    let quarter = BigRational::new(BigInt::from(1), BigInt::from(4));
    if tau.is_negative() || tau > quarter {
        return Err(format!("RNG bias tau out of range [0, 1/4]: {tau}"));
    }
    let claimed = parse_rat(payload.get("claimed_bound").ok_or("Missing claimed_bound")?)?;

    let mut max_wins: i64 = 0;
    let choices = [-1i64, 1i64];
    for &a0 in &choices {
        for &a1 in &choices {
            for &b0 in &choices {
                for &b1 in &choices {
                    let a_arr = [a0, a1];
                    let b_arr = [b0, b1];
                    let mut wins = 0i64;
                    for a in 0..2 {
                        for b in 0..2 {
                            let target = if a == 1 && b == 1 { -1 } else { 1 };
                            if a_arr[a] * b_arr[b] == target {
                                wins += 1;
                            }
                        }
                    }
                    if wins > max_wins {
                        max_wins = wins;
                    }
                }
            }
        }
    }

    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    let p_in = (&half + &tau) * (&half + &tau);
    let exact_upper = BigRational::from_integer(BigInt::from(max_wins)) * p_in;
    if claimed < exact_upper {
        return Err(format!("Claimed CHSH bound {claimed} is tighter than verified upper bound {exact_upper}"));
    }
    Ok(json!({ "verified": true, "strategies_checked": 16, "max_deterministic_wins_of_4": max_wins }))
}

fn verify_eberhard_fin81(payload: &Value) -> Result<Value, String> {
    let form = payload.get("form").and_then(|x| x.as_str()).unwrap_or("CH");
    let claimed = payload.get("claimed_bound").map(parse_rat).transpose()?.unwrap_or_else(BigRational::zero);
    let mut max_val = i64::MIN;
    let mut checked = 0i64;
    // 0 = "+", 1 = "-", 2 = "no_click"
    for a0 in 0..3 {
        for a1 in 0..3 {
            for b0 in 0..3 {
                for b1 in 0..3 {
                    let pa0 = i64::from(a0 == 0);
                    let pa1 = i64::from(a1 == 0);
                    let pb0 = i64::from(b0 == 0);
                    let pb1 = i64::from(b1 == 0);
                    let val = match form {
                        "CH" => pa0 * pb0 + pa0 * pb1 + pa1 * pb0 - pa1 * pb1 - pa0 - pb0,
                        "Eberhard" => pa0 * pb0 - pa0 * (1 - pb1) - (1 - pa1) * pb0 - pa1 * pb1,
                        other => return Err(format!("Unsupported CH/Eberhard form: {other}")),
                    };
                    if val > max_val {
                        max_val = val;
                    }
                    checked += 1;
                }
            }
        }
    }
    if claimed < BigRational::from_integer(BigInt::from(max_val)) {
        return Err(format!("Claimed {form} bound {claimed} < verified max {max_val}"));
    }
    Ok(json!({ "verified": true, "form": form, "strategies_checked": checked, "fair_sampling_required": false }))
}

fn verify_evariable_martingale(payload: &Value) -> Result<Value, String> {
    let ksi = parse_rat(payload.get("ksi").ok_or("Missing ksi")?)?;
    let bet = parse_rat(payload.get("bet_fraction").ok_or("Missing bet_fraction")?)?;
    let zero = BigRational::zero();
    let one = BigRational::one();
    if ksi <= zero || ksi >= one {
        return Err(format!("ksi must lie in (0, 1), got {ksi}"));
    }
    let e_win = &one + &bet * (&one - &ksi);
    let e_loss = &one - &bet * &ksi;
    if e_win < zero || e_loss < zero {
        return Err(format!("E-variable non-negativity violated: E(1)={e_win}, E(0)={e_loss}"));
    }
    let exp_at_ksi = &ksi * &e_win + (&one - &ksi) * &e_loss;
    if e_loss > one || exp_at_ksi > one {
        return Err("Supermartingale condition E[E] <= 1 violated".to_string());
    }
    Ok(json!({ "verified": true }))
}

fn verify_omega_operating_box(payload: &Value) -> Result<Value, String> {
    let box_obj = payload.get("box").and_then(|x| x.as_object()).ok_or("Missing box")?;
    let obs = payload.get("obligations").and_then(|x| x.as_array()).ok_or("Missing obligations")?;
    let zero = BigRational::zero();

    for ob in obs {
        let id = ob.get("id").and_then(|x| x.as_str()).unwrap_or("?");
        let kind = ob.get("kind").and_then(|x| x.as_str()).ok_or("Missing obligation kind")?;
        let var = ob.get("var").and_then(|x| x.as_str()).ok_or("Missing obligation var")?;
        let iv = box_obj.get(var).ok_or_else(|| format!("Box missing var '{var}'"))?;
        let lo = parse_rat(iv.get("lo").ok_or("Missing lo")?)?;
        let hi = parse_rat(iv.get("hi").ok_or("Missing hi")?)?;
        if lo > hi {
            return Err(format!("Invalid interval for {var}: lo > hi"));
        }
        match kind {
            "ne_zero" => {
                if lo <= zero && zero <= hi {
                    return Err(format!("Obligation '{id}' ({var} != 0) FAILS on box [{lo}, {hi}]"));
                }
            }
            "gt" => {
                let b = parse_rat(ob.get("bound").ok_or("Missing bound")?)?;
                if !(lo > b) {
                    return Err(format!("Obligation '{id}' ({var} > {b}) FAILS on box"));
                }
            }
            "lt" => {
                let b = parse_rat(ob.get("bound").ok_or("Missing bound")?)?;
                if !(hi < b) {
                    return Err(format!("Obligation '{id}' ({var} < {b}) FAILS on box"));
                }
            }
            "abs_lt" => {
                let b = parse_rat(ob.get("bound").ok_or("Missing bound")?)?;
                let amax = if lo.abs() > hi.abs() { lo.abs() } else { hi.abs() };
                if !(amax < b) {
                    return Err(format!("Obligation '{id}' (|{var}| < {b}) FAILS on box"));
                }
            }
            other => return Err(format!("Unknown obligation kind: {other}")),
        }
    }
    Ok(json!({ "verified": true, "all_omega_discharged": true }))
}

fn verify_nc_sos_qext(payload: &Value) -> Result<Value, String> {
    let d_i64 = payload.get("radicand_d").and_then(|x| x.as_i64()).unwrap_or(1);
    if d_i64 <= 0 {
        return Err(format!("Invalid radicand_d: {d_i64}"));
    }
    let d = BigRational::from_integer(BigInt::from(d_i64));
    let zero = BigRational::zero();

    let parse_qext = |v: &Value| -> Result<(BigRational, BigRational), String> {
        if let Some(obj) = v.as_object() {
            if obj.contains_key("a") || obj.contains_key("b") {
                let a = obj.get("a").map(parse_rat).transpose()?.unwrap_or_else(BigRational::zero);
                let b = obj.get("b").map(parse_rat).transpose()?.unwrap_or_else(BigRational::zero);
                return Ok((a, b));
            }
        }
        Ok((parse_rat(v)?, BigRational::zero()))
    };

    let q_is_pos = |(a, b): &(BigRational, BigRational)| -> bool {
        // Exact positivity of a + b*sqrt(d) > 0 without floating point!
        // Cases:
        //   a >= 0, b >= 0 -> positive iff (a > 0 || b > 0)
        //   a <= 0, b <= 0 -> false
        //   a > 0, b < 0   -> positive iff a^2 > b^2 * d
        //   a < 0, b > 0   -> positive iff b^2 * d > a^2
        if *a >= zero && *b >= zero {
            *a > zero || *b > zero
        } else if *a <= zero && *b <= zero {
            false
        } else if *a > zero {
            a * a > b * b * &d
        } else {
            b * b * &d > a * a
        }
    };

    let involutory: BTreeSet<String> = payload
        .get("involutory_ops")
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(|s| s.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let self_adjoint: BTreeSet<String> = payload
        .get("self_adjoint_ops")
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(|s| s.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let mut commuting: BTreeSet<(String, String)> = BTreeSet::new();
    if let Some(pairs) = payload.get("commuting_pairs").and_then(|x| x.as_array()) {
        for pair in pairs {
            if let Some(pa) = pair.as_array() {
                if pa.len() == 2 {
                    if let (Some(u), Some(v)) = (pa[0].as_str(), pa[1].as_str()) {
                        commuting.insert((u.to_string(), v.to_string()));
                        commuting.insert((v.to_string(), u.to_string()));
                    }
                }
            }
        }
    }

    let canon_word = |mut w: Vec<String>| -> Vec<String> {
        let mut changed = true;
        while changed {
            changed = false;
            let mut i = 0;
            while i + 1 < w.len() {
                if w[i] == w[i + 1] && involutory.contains(&w[i]) {
                    w.drain(i..=i + 1);
                    changed = true;
                    continue;
                }
                if commuting.contains(&(w[i].clone(), w[i + 1].clone())) && w[i] > w[i + 1] {
                    w.swap(i, i + 1);
                    changed = true;
                }
                i += 1;
            }
        }
        w
    };

    let add_term = |acc: &mut BTreeMap<Vec<String>, (BigRational, BigRational)>,
                    w: Vec<String>,
                    c: (BigRational, BigRational)| {
        let cw = canon_word(w);
        let entry = acc.entry(cw.clone()).or_insert_with(|| (BigRational::zero(), BigRational::zero()));
        entry.0 += c.0;
        entry.1 += c.1;
        if entry.0.is_zero() && entry.1.is_zero() {
            acc.remove(&cw);
        }
    };

    let mut target_poly: BTreeMap<Vec<String>, (BigRational, BigRational)> = BTreeMap::new();
    for term in payload.get("target_terms").and_then(|x| x.as_array()).ok_or("Missing target_terms")? {
        let w: Vec<String> = term
            .get("word")
            .and_then(|x| x.as_array())
            .ok_or("Missing word")?
            .iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect();
        let c = parse_qext(term.get("coeff").ok_or("Missing coeff")?)?;
        add_term(&mut target_poly, w, c);
    }

    let mut sos_poly: BTreeMap<Vec<String>, (BigRational, BigRational)> = BTreeMap::new();
    let squares = payload.get("sos_squares").and_then(|x| x.as_array()).ok_or("Missing sos_squares")?;
    if squares.is_empty() {
        return Err("NC-SOS requires at least one square".to_string());
    }
    for sq in squares {
        let w_k = sq.get("weight").map(&parse_qext).transpose()?.unwrap_or((BigRational::one(), BigRational::zero()));
        if !q_is_pos(&w_k) {
            return Err("NC-SOS weight is not strictly positive".to_string());
        }
        let mut p_terms: Vec<(Vec<String>, (BigRational, BigRational))> = Vec::new();
        for t in sq.get("poly").and_then(|x| x.as_array()).ok_or("Missing poly")? {
            let w: Vec<String> = t
                .get("word")
                .and_then(|x| x.as_array())
                .ok_or("Missing word")?
                .iter()
                .filter_map(|s| s.as_str().map(String::from))
                .collect();
            let c = parse_qext(t.get("coeff").ok_or("Missing coeff")?)?;
            p_terms.push((w, c));
        }
        for (w1, c1) in &p_terms {
            let dw1: Vec<String> = w1
                .iter()
                .rev()
                .map(|s| {
                    if self_adjoint.contains(s) {
                        s.clone()
                    } else if let Some(stripped) = s.strip_suffix('†') {
                        stripped.to_string()
                    } else {
                        format!("{s}†")
                    }
                })
                .collect();
            for (w2, c2) in &p_terms {
                let c12 = (&c1.0 * &c2.0 + &c1.1 * &c2.1 * &d, &c1.0 * &c2.1 + &c1.1 * &c2.0);
                let prod = (&w_k.0 * &c12.0 + &w_k.1 * &c12.1 * &d, &w_k.0 * &c12.1 + &w_k.1 * &c12.0);
                let mut combined = dw1.clone();
                combined.extend(w2.iter().cloned());
                add_term(&mut sos_poly, combined, prod);
            }
        }
    }

    if sos_poly != target_poly {
        return Err(format!("NC-SOS identity mismatch over Q(sqrt({d_i64}))"));
    }
    Ok(json!({ "verified": true, "field": format!("Q(sqrt({d_i64}))"), "num_squares": squares.len() }))
}

fn dispatch_arith(payload: &Value) -> Result<Value, String> {
    let kind = payload.get("arith_kind").and_then(|x| x.as_str()).ok_or("Missing arith_kind")?;
    match kind {
        "chsh_fin16" => verify_chsh_fin16(payload),
        "eberhard_fin81" => verify_eberhard_fin81(payload),
        "evariable_martingale" => verify_evariable_martingale(payload),
        "omega_operating_box" => verify_omega_operating_box(payload),
        "nc_sos_qext" => verify_nc_sos_qext(payload),
        other => Err(format!("Unsupported arith_kind in Rust checker: {other}")),
    }
}

// ---------------------------------------------------------------------------
// Lean 4 & phys-lite Independent Checks
// ---------------------------------------------------------------------------

fn verify_lean4(cert: &Value) -> Result<Value, String> {
    let p = cert.get("payload").ok_or("Missing payload")?;
    let stmt = p.get("statement_text").and_then(|x| x.as_str()).ok_or("Missing statement_text")?;
    let expected = p.get("statement_sha256").and_then(|x| x.as_str()).ok_or("Missing statement_sha256")?;
    let actual = canonical_sha256(&Value::String(stmt.to_string()));
    if actual != expected {
        return Err(format!("Statement SHA-256 mismatch: expected {actual}, got {expected}"));
    }
    let axioms = p.get("axioms_used").and_then(|x| x.as_array()).ok_or("Missing axioms_used")?;
    let banned = ["sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"];
    let std_ax = ["propext", "Classical.choice", "Quot.sound"];
    for ax in axioms {
        let a = ax.as_str().ok_or("Non-string axiom")?;
        if banned.contains(&a) {
            return Err(format!("Lean 4 proof uses forbidden axiom: {a}"));
        }
        if !std_ax.contains(&a) {
            return Err(format!("Lean 4 proof uses undeclared non-standard axiom: {a}"));
        }
    }
    Ok(json!({ "verified": true, "backend": "lean4", "checker": "veriphy-kernel-rs" }))
}

fn expr_contains_const(v: &Value, needle: &str) -> bool {
    if let Some(obj) = v.as_object() {
        if obj.get("tag").and_then(|x| x.as_str()) == Some("Const")
            && obj.get("sym").and_then(|x| x.as_str()) == Some(needle)
        {
            return true;
        }
        return obj.values().any(|child| expr_contains_const(child, needle));
    }
    if let Some(arr) = v.as_array() {
        return arr.iter().any(|child| expr_contains_const(child, needle));
    }
    false
}

fn filter_entails(provided: &str, required: &str) -> bool {
    provided == "everywhere" || provided == required
}

fn binder_required_filter(head: &str) -> Result<&'static str, String> {
    match head {
        "Forall" | "Exists" | "FinSum" => Ok("everywhere"),
        "Integral" | "Expect" | "DistBind" => Ok("ae"),
        "Deriv" => Ok("nhds"),
        "Limit" => Ok("filter_arg"),
        other => Err(format!("Unknown binder head: {other}")),
    }
}

fn verify_phys_lite(cert: &Value) -> Result<Value, String> {
    let payload = cert.get("payload").ok_or("Missing payload")?;

    // 1. Conservative acyclic definitions
    if let Some(defs) = payload.get("definitions").and_then(|x| x.as_array()) {
        for d in defs {
            let name = d.get("name").and_then(|x| x.as_str()).ok_or("Missing def name")?;
            let body = d.get("body").ok_or("Missing def body")?;
            if expr_contains_const(body, name) {
                return Err(format!("Non-conservative recursive definition rejected: {name}"));
            }
        }
    }

    // 2. Probability monad check: raw_sample forbidden anywhere in steps
    let steps = payload.get("steps").and_then(|x| x.as_array()).ok_or("Missing steps")?;
    if steps.is_empty() {
        return Err("Certificate has zero steps".to_string());
    }
    if expr_contains_const(payload, "raw_sample") {
        return Err("Monad violation: raw_sample is forbidden".to_string());
    }

    // 3. Rules map for filter checking
    let mut rule_filters: BTreeMap<String, String> = BTreeMap::new();
    if let Some(rules) = payload.get("rules").and_then(|x| x.as_array()) {
        for r in rules {
            if let Some(rid) = r.get("id").and_then(|x| x.as_str()) {
                let fk = r.get("filter_kind").and_then(|x| x.as_str()).unwrap_or("everywhere");
                rule_filters.insert(rid.to_string(), fk.to_string());
            }
        }
    }

    // 4. Verify steps (including CongFilter locality check & ArithStep)
    for st in steps {
        let rule = st.get("rule").and_then(|x| x.as_str()).ok_or("Missing step rule")?;
        if rule == "CongFilter" {
            let head = st.get("binder_head").and_then(|x| x.as_str()).ok_or("Missing binder_head")?;
            let req = binder_required_filter(head)?;
            let body = st.get("body_steps").and_then(|x| x.as_array()).ok_or("Missing body_steps")?;
            for sub in body {
                let sub_rule = sub.get("rule").and_then(|x| x.as_str()).unwrap_or("");
                if sub_rule == "ApplyRule" || sub_rule == "ApplyCond" {
                    let rid = sub.get("rule_id").and_then(|x| x.as_str()).ok_or("Missing rule_id")?;
                    let prov = rule_filters.get(rid).map(|s| s.as_str()).unwrap_or("everywhere");
                    if !filter_entails(prov, req) {
                        return Err(format!(
                            "Locality filter violation under '{head}': '{prov}' does not entail '{req}'"
                        ));
                    }
                }
            }
        } else if rule == "ArithStep" {
            let ap = st.get("arith_payload").ok_or("Missing arith_payload")?;
            dispatch_arith(ap)?;
        }
    }

    // 5. Grounding linter (forbidden raw consts)
    if let Some(g) = cert.get("grounding") {
        if g.get("enforce").and_then(|x| x.as_bool()) == Some(true) {
            if let Some(forb) = g.get("forbidden_raw_consts").and_then(|x| x.as_array()) {
                for fc in forb {
                    if let Some(name) = fc.as_str() {
                        if expr_contains_const(payload, name) {
                            return Err(format!("Grounding linter failure: forbidden raw const '{name}'"));
                        }
                    }
                }
            }
        }
    }

    // 6. Operating-point Omega box discharge
    if let Some(ob) = payload.get("operating_box_check") {
        verify_omega_operating_box(ob)?;
    }

    Ok(json!({
        "verified": true,
        "backend": "phys-lite",
        "checker": "veriphy-kernel-rs",
        "certificate_sha256": canonical_sha256(cert)
    }))
}

fn verify_certificate(cert: &Value) -> Result<Value, String> {
    let schema = cert.get("schema_version").and_then(|x| x.as_str()).unwrap_or("");
    if schema != "veriphy.cert.v1" {
        return Err(format!("Unsupported schema_version: '{schema}'"));
    }
    let backend = cert.get("backend").and_then(|x| x.as_str()).unwrap_or("");
    match backend {
        "cert-arith" => {
            let p = cert.get("payload").ok_or("Missing payload")?;
            let res = dispatch_arith(p)?;
            Ok(json!({
                "verified": true,
                "backend": "cert-arith",
                "checker": "veriphy-kernel-rs",
                "certificate_sha256": canonical_sha256(cert),
                "result": res
            }))
        }
        "lean4" => verify_lean4(cert),
        "phys-lite" => verify_phys_lite(cert),
        other => Err(format!("Unknown backend: '{other}'")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: veriphy-kernel-rs <cert.json | ->");
        std::process::exit(2);
    }
    let raw = if args[1] == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).expect("stdin read failed");
        buf
    } else {
        std::fs::read_to_string(&args[1]).expect("file read failed")
    };
    let parsed: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            println!("{}", json!({ "verified": false, "error": format!("JSON parse error: {e}") }));
            std::process::exit(1);
        }
    };
    match verify_certificate(&parsed) {
        Ok(ok) => {
            println!("{}", canonical_json_str(&ok));
            std::process::exit(0);
        }
        Err(err) => {
            println!("{}", canonical_json_str(&json!({ "verified": false, "error": err })));
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chsh_and_eberhard_exact() {
        let chsh = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": { "arith_kind": "chsh_fin16", "tau": "0/1", "claimed_bound": "3/4" }
        });
        assert!(verify_certificate(&chsh).is_ok());

        let bad_chsh = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": { "arith_kind": "chsh_fin16", "tau": "0/1", "claimed_bound": "7/10" }
        });
        assert!(verify_certificate(&bad_chsh).is_err());

        let eb = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": { "arith_kind": "eberhard_fin81", "form": "Eberhard", "claimed_bound": "0/1" }
        });
        assert!(verify_certificate(&eb).is_ok());
    }

    #[test]
    fn test_tsirelson_nc_sos_qsqrt2() {
        let cert = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": {
                "arith_kind": "nc_sos_qext",
                "radicand_d": 2,
                "involutory_ops": ["A0", "A1", "B0", "B1"],
                "self_adjoint_ops": ["A0", "A1", "B0", "B1"],
                "commuting_pairs": [["A0", "B0"], ["A0", "B1"], ["A1", "B0"], ["A1", "B1"]],
                "target_terms": [
                    { "word": [], "coeff": { "a": 0, "b": 2 } },
                    { "word": ["A0", "B0"], "coeff": { "a": -1, "b": 0 } },
                    { "word": ["A0", "B1"], "coeff": { "a": -1, "b": 0 } },
                    { "word": ["A1", "B0"], "coeff": { "a": -1, "b": 0 } },
                    { "word": ["A1", "B1"], "coeff": { "a": 1, "b": 0 } }
                ],
                "sos_squares": [
                    {
                        "weight": { "a": 0, "b": 1 },
                        "poly": [
                            { "word": ["A0"], "coeff": { "a": 0, "b": "1/2" } },
                            { "word": ["B0"], "coeff": { "a": "-1/2", "b": 0 } },
                            { "word": ["B1"], "coeff": { "a": "-1/2", "b": 0 } }
                        ]
                    },
                    {
                        "weight": { "a": 0, "b": 1 },
                        "poly": [
                            { "word": ["A1"], "coeff": { "a": 0, "b": "1/2" } },
                            { "word": ["B0"], "coeff": { "a": "-1/2", "b": 0 } },
                            { "word": ["B1"], "coeff": { "a": "1/2", "b": 0 } }
                        ]
                    }
                ]
            }
        });
        assert!(verify_certificate(&cert).is_ok());
    }
}
