//! veriphy-kernel-rs: Full-parity independent certificate verifier for `veriphy.cert.v1`.
//! Independently checks `phys-lite`, all 15 `cert-arith` verifiers (including outward-rounded
//! RInterval transcendental bounds & Q(sqrt(d)) NC-SOS), and `lean4` attestations.

mod arith;
mod interval;
mod phys_lite;

use crate::arith::dispatch_arith;
use crate::phys_lite::verify_phys_lite;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Write};

fn canonical_json_str(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap(),
        Value::Array(arr) => format!("[{}]", arr.iter().map(canonical_json_str).collect::<Vec<_>>().join(",")),
        Value::Object(map) => {
            let mut sorted: BTreeMap<&str, &Value> = BTreeMap::new();
            for (k, val) in map { sorted.insert(k.as_str(), val); }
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
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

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
    let allowed_extra: Vec<&str> = p
        .get("declared_physics_axioms")
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    for ax in axioms {
        let a = ax.as_str().ok_or("Non-string axiom")?;
        if banned.contains(&a) {
            return Err(format!("Lean 4 proof uses forbidden axiom: {a}"));
        }
        if !std_ax.contains(&a) && !allowed_extra.contains(&a) {
            return Err(format!("Lean 4 proof uses undeclared non-standard axiom: {a}"));
        }
    }
    let mode = p.get("verification_mode").and_then(|x| x.as_str()).unwrap_or("attestation");
    if mode == "attestation" {
        if p.get("allow_unverified_attestation").and_then(|x| x.as_bool()) != Some(true) {
            return Err(
                "Unsigned Lean 4 attestation REJECTED by default trust boundary; pass allow_unverified_attestation=true to quarantine in bucket C"
                    .to_string(),
            );
        }
        return Ok(json!({
            "verified": true,
            "backend": "lean4",
            "checker": "veriphy-kernel-rs",
            "live_checked": false,
            "attestation_only": true,
            "trust_tag": "UNVERIFIED_ATTESTATION"
        }));
    }
    Err(format!("Unsupported offline Lean 4 mode in Rust checker: '{mode}'"))
}

fn verify_certificate(cert: &Value) -> Result<Value, String> {
    let schema = cert.get("schema_version").and_then(|x| x.as_str()).unwrap_or("");
    if schema != "veriphy.cert.v1" {
        return Err(format!("Unsupported schema_version: '{schema}'"));
    }
    let sha = canonical_sha256(cert);
    let backend = cert.get("backend").and_then(|x| x.as_str()).unwrap_or("");
    match backend {
        "cert-arith" => {
            let p = cert.get("payload").ok_or("Missing payload")?;
            let res = dispatch_arith(p)?;
            Ok(json!({
                "verified": true,
                "backend": "cert-arith",
                "checker": "veriphy-kernel-rs",
                "certificate_sha256": sha,
                "result": res
            }))
        }
        "lean4" => verify_lean4(cert),
        "phys-lite" => verify_phys_lite(cert, sha),
        other => Err(format!("Unknown backend: '{other}'")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: veriphy-kernel-rs <cert.json | - | --batch>");
        std::process::exit(2);
    }
    if args[1] == "--batch" {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        for line_res in stdin.lock().lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            let report = match serde_json::from_str::<Value>(s) {
                Ok(parsed) => match verify_certificate(&parsed) {
                    Ok(ok) => ok,
                    Err(err) => json!({ "verified": false, "error": err }),
                },
                Err(e) => json!({ "verified": false, "error": format!("JSON parse error: {e}") }),
            };
            let _ = writeln!(out, "{}", canonical_json_str(&report));
        }
        let _ = out.flush();
        std::process::exit(0);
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
    fn test_chsh_eberhard_and_qm_interval() {
        let chsh = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": { "arith_kind": "chsh_fin16", "tau": "0/1", "claimed_bound": "3/4" }
        });
        assert!(verify_certificate(&chsh).is_ok());

        let qm = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": { "arith_kind": "qm_chsh_interval", "visibility_lo": "75/100", "visibility_hi": "90/100" }
        });
        assert!(verify_certificate(&qm).is_ok());
    }

    #[test]
    fn test_tensor_bianchi_and_euler_lagrange_in_rust() {
        let bianchi = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": {
                "arith_kind": "tensor_poly",
                "use_bianchi": true,
                "lhs_terms": [
                    { "coeff": 1, "factors": [{ "name": "R", "indices": [{"name":"a"},{"name":"b"},{"name":"c"},{"name":"d"}] }] },
                    { "coeff": 1, "factors": [{ "name": "R", "indices": [{"name":"a"},{"name":"c"},{"name":"d"},{"name":"b"}] }] },
                    { "coeff": 1, "factors": [{ "name": "R", "indices": [{"name":"a"},{"name":"d"},{"name":"b"},{"name":"c"}] }] }
                ],
                "rhs_terms": []
            }
        });
        assert!(verify_certificate(&bianchi).is_ok());

        let el = json!({
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "payload": {
                "arith_kind": "euler_lagrange_poly",
                "mode": "particle",
                "q": "q", "qdot": "qdot", "qddot": "qddot",
                "lagrangian": {
                    "op": "sub",
                    "a": { "op": "mul", "a": { "op": "num", "val": "1/2" }, "b": { "op": "mul", "a": { "op": "var", "name": "m" }, "b": { "op": "pow", "a": { "op": "var", "name": "qdot" }, "exp": 2 } } },
                    "b": { "op": "mul", "a": { "op": "num", "val": "1/2" }, "b": { "op": "mul", "a": { "op": "var", "name": "k" }, "b": { "op": "pow", "a": { "op": "var", "name": "q" }, "exp": 2 } } }
                },
                "claimed_eom": {
                    "op": "add",
                    "a": { "op": "mul", "a": { "op": "var", "name": "m" }, "b": { "op": "var", "name": "qddot" } },
                    "b": { "op": "mul", "a": { "op": "var", "name": "k" }, "b": { "op": "var", "name": "q" } }
                }
            }
        });
        assert!(verify_certificate(&el).is_ok());
    }
}
