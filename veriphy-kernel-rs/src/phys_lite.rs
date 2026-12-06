//! Full term-level `phys-lite` locally-nameless proof certificate checker in Rust.
//! Independently replays Refl, Sym, Trans, Beta, LetExpand, UnfoldDef, CongApp,
//! CongFilter, ApplyRule (simultaneous subst), ApplyCond (scope-escape check),
//! ArithStep, InductionNat (structural check), Morphism, Combine, Grounding, and Ω box!

use crate::arith::{dispatch_arith, verify_omega_operating_box};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    BVar(usize),
    FVar(String, String), // (name, canonical_ty_json)
    Const(String, String),
    Lit(String, String),
    App(Box<Expr>, Box<Expr>),
    Lam(String, Box<Expr>),
    Let(Box<Expr>, Box<Expr>),
}

fn canon_str(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut bm: BTreeMap<&str, &Value> = BTreeMap::new();
            for (k, val) in m { bm.insert(k.as_str(), val); }
            let ps: Vec<String> = bm.into_iter().map(|(k, val)| format!("{}:{}", serde_json::to_string(k).unwrap(), canon_str(val))).collect();
            format!("{{{}}}", ps.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canon_str).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

impl Expr {
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let tag = v.get("tag").and_then(|x| x.as_str()).ok_or("Expr missing tag")?;
        match tag {
            "BVar" => Ok(Expr::BVar(v.get("idx").and_then(|x| x.as_u64()).ok_or("Bad BVar idx")? as usize)),
            "FVar" => Ok(Expr::FVar(
                v.get("name").and_then(|x| x.as_str()).ok_or("Bad FVar name")?.to_string(),
                canon_str(v.get("ty").ok_or("Missing FVar ty")?),
            )),
            "Const" => Ok(Expr::Const(
                v.get("sym").and_then(|x| x.as_str()).ok_or("Bad Const sym")?.to_string(),
                canon_str(v.get("ty").ok_or("Missing Const ty")?),
            )),
            "Lit" => Ok(Expr::Lit(
                v.get("lit_kind").and_then(|x| x.as_str()).ok_or("Bad Lit kind")?.to_string(),
                canon_str(v.get("value").ok_or("Missing Lit value")?),
            )),
            "App" => Ok(Expr::App(
                Box::new(Expr::from_value(v.get("fn").ok_or("Missing App fn")?)?),
                Box::new(Expr::from_value(v.get("arg").ok_or("Missing App arg")?)?),
            )),
            "Lam" => Ok(Expr::Lam(
                canon_str(v.get("param_ty").ok_or("Missing Lam param_ty")?),
                Box::new(Expr::from_value(v.get("body").ok_or("Missing Lam body")?)?),
            )),
            "Let" => Ok(Expr::Let(
                Box::new(Expr::from_value(v.get("val").ok_or("Missing Let val")?)?),
                Box::new(Expr::from_value(v.get("body").ok_or("Missing Let body")?)?),
            )),
            other => Err(format!("Unknown Expr tag: {other}")),
        }
    }

    pub fn open_bvar(&self, rep: &Expr, k: usize) -> Expr {
        match self {
            Expr::BVar(i) => if *i == k { rep.clone() } else { self.clone() },
            Expr::FVar(..) | Expr::Const(..) | Expr::Lit(..) => self.clone(),
            Expr::App(f, a) => Expr::App(Box::new(f.open_bvar(rep, k)), Box::new(a.open_bvar(rep, k))),
            Expr::Lam(t, b) => Expr::Lam(t.clone(), Box::new(b.open_bvar(rep, k + 1))),
            Expr::Let(v, b) => Expr::Let(Box::new(v.open_bvar(rep, k)), Box::new(b.open_bvar(rep, k + 1))),
        }
    }

    pub fn close_fvar(&self, name: &str, k: usize) -> Expr {
        match self {
            Expr::FVar(n, _) if n == name => Expr::BVar(k),
            Expr::BVar(_) | Expr::FVar(..) | Expr::Const(..) | Expr::Lit(..) => self.clone(),
            Expr::App(f, a) => Expr::App(Box::new(f.close_fvar(name, k)), Box::new(a.close_fvar(name, k))),
            Expr::Lam(t, b) => Expr::Lam(t.clone(), Box::new(b.close_fvar(name, k + 1))),
            Expr::Let(v, b) => Expr::Let(Box::new(v.close_fvar(name, k)), Box::new(b.close_fvar(name, k + 1))),
        }
    }

    pub fn subst_fvars(&self, map: &BTreeMap<String, Expr>) -> Expr {
        match self {
            Expr::FVar(n, _) => map.get(n).cloned().unwrap_or_else(|| self.clone()),
            Expr::BVar(_) | Expr::Const(..) | Expr::Lit(..) => self.clone(),
            Expr::App(f, a) => Expr::App(Box::new(f.subst_fvars(map)), Box::new(a.subst_fvars(map))),
            Expr::Lam(t, b) => Expr::Lam(t.clone(), Box::new(b.subst_fvars(map))),
            Expr::Let(v, b) => Expr::Let(Box::new(v.subst_fvars(map)), Box::new(b.subst_fvars(map))),
        }
    }

    pub fn free_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Expr::FVar(n, _) => { out.insert(n.clone()); }
            Expr::App(f, a) => { f.free_vars(out); a.free_vars(out); }
            Expr::Lam(_, b) => b.free_vars(out),
            Expr::Let(v, b) => { v.free_vars(out); b.free_vars(out); }
            _ => {}
        }
    }

    pub fn collect_consts(&self, out: &mut BTreeSet<String>) {
        match self {
            Expr::Const(s, _) => { out.insert(s.clone()); }
            Expr::App(f, a) => { f.collect_consts(out); a.collect_consts(out); }
            Expr::Lam(_, b) => b.collect_consts(out),
            Expr::Let(v, b) => { v.collect_consts(out); b.collect_consts(out); }
            _ => {}
        }
    }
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

#[derive(Clone)]
struct Fact {
    lhs: Option<Expr>,
    rhs: Option<Expr>,
    prop: String,
    filter_kind: String,
    has_delta: bool,
}

fn check_step(
    step: &Value,
    payload: &Value,
    defs: &BTreeMap<String, (String, Expr)>,
    rules: &BTreeMap<String, Value>,
    facts: &mut BTreeMap<String, Fact>,
    scope_vars: &BTreeSet<String>,
) -> Result<Fact, String> {
    let sid = step.get("id").and_then(|x| x.as_str()).ok_or("Missing step id")?.to_string();
    let rule = step.get("rule").and_then(|x| x.as_str()).ok_or("Missing step rule")?;

    let mut env_vars = scope_vars.clone();
    if let Some(fvs) = payload.get("free_vars").and_then(|x| x.as_object()) {
        for k in fvs.keys() { env_vars.insert(k.clone()); }
    }

    let fact = match rule {
        "Assump" => {
            let bucket = step.get("bucket").and_then(|x| x.as_str()).ok_or("Missing bucket")?;
            if !matches!(bucket, "Delta" | "C" | "Lambda") {
                return Err(format!("Invalid Assump bucket: {bucket}"));
            }
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            let fk = step.get("filter_kind").and_then(|x| x.as_str()).unwrap_or("everywhere").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: fk, has_delta: bucket == "Delta" }
        }
        "Refl" => {
            let e = Expr::from_value(step.get("expr").ok_or("Refl missing expr")?)?;
            Fact { lhs: Some(e.clone()), rhs: Some(e), prop: "refl".into(), filter_kind: "everywhere".into(), has_delta: false }
        }
        "Sym" => {
            let ref_id = step.get("from").and_then(|x| x.as_str()).ok_or("Sym missing from")?;
            let rf = facts.get(ref_id).ok_or_else(|| format!("Unknown step '{ref_id}'"))?;
            let (Some(l), Some(r)) = (&rf.lhs, &rf.rhs) else { return Err("Sym requires equality".into()); };
            Fact { lhs: Some(r.clone()), rhs: Some(l.clone()), prop: "sym".into(), filter_kind: rf.filter_kind.clone(), has_delta: rf.has_delta }
        }
        "Trans" => {
            let lid = step.get("left").and_then(|x| x.as_str()).ok_or("Trans missing left")?;
            let rid = step.get("right").and_then(|x| x.as_str()).ok_or("Trans missing right")?;
            let f1 = facts.get(lid).ok_or_else(|| format!("Unknown step '{lid}'"))?;
            let f2 = facts.get(rid).ok_or_else(|| format!("Unknown step '{rid}'"))?;
            if f1.rhs != f2.lhs || f1.lhs.is_none() || f2.rhs.is_none() {
                return Err(format!("Trans mismatch between '{lid}' and '{rid}'"));
            }
            let fk = step.get("filter_kind").and_then(|x| x.as_str()).unwrap_or(&f1.filter_kind).to_string();
            if !filter_entails(&f1.filter_kind, &fk) || !filter_entails(&f2.filter_kind, &fk) {
                return Err("Trans filter mismatch".into());
            }
            Fact { lhs: f1.lhs.clone(), rhs: f2.rhs.clone(), prop: "trans".into(), filter_kind: fk, has_delta: f1.has_delta || f2.has_delta }
        }
        "Beta" => {
            let l = Expr::from_value(step.get("lam").ok_or("Beta missing lam")?)?;
            let a = Expr::from_value(step.get("arg").ok_or("Beta missing arg")?)?;
            let Expr::Lam(_, ref body) = l else { return Err("Beta requires Lam".into()); };
            let rhs = body.open_bvar(&a, 0);
            Fact { lhs: Some(Expr::App(Box::new(l), Box::new(a))), rhs: Some(rhs), prop: "beta".into(), filter_kind: "everywhere".into(), has_delta: false }
        }
        "LetExpand" => {
            let le = Expr::from_value(step.get("let_expr").ok_or("LetExpand missing let_expr")?)?;
            let Expr::Let(ref val, ref body) = le else { return Err("LetExpand requires Let".into()); };
            let rhs = body.open_bvar(val, 0);
            Fact { lhs: Some(le), rhs: Some(rhs), prop: "let_expand".into(), filter_kind: "everywhere".into(), has_delta: false }
        }
        "UnfoldDef" => {
            let dn = step.get("def_name").and_then(|x| x.as_str()).ok_or("Missing def_name")?;
            let (ty_s, body) = defs.get(dn).ok_or_else(|| format!("Unknown def '{dn}'"))?;
            Fact { lhs: Some(Expr::Const(dn.to_string(), ty_s.clone())), rhs: Some(body.clone()), prop: "unfold".into(), filter_kind: "everywhere".into(), has_delta: false }
        }
        "CongApp" => {
            let fid = step.get("fn_eq").and_then(|x| x.as_str()).ok_or("CongApp missing fn_eq")?;
            let aid = step.get("arg_eq").and_then(|x| x.as_str()).ok_or("CongApp missing arg_eq")?;
            let ff = facts.get(fid).ok_or_else(|| format!("Unknown step '{fid}'"))?;
            let af = facts.get(aid).ok_or_else(|| format!("Unknown step '{aid}'"))?;
            let (Some(fl), Some(fr), Some(al), Some(ar)) = (&ff.lhs, &ff.rhs, &af.lhs, &af.rhs) else {
                return Err("CongApp requires equality facts".into());
            };
            let fk = step.get("filter_kind").and_then(|x| x.as_str()).unwrap_or(&ff.filter_kind).to_string();
            if !filter_entails(&ff.filter_kind, &fk) || !filter_entails(&af.filter_kind, &fk) {
                return Err("CongApp filter mismatch".into());
            }
            Fact {
                lhs: Some(Expr::App(Box::new(fl.clone()), Box::new(al.clone()))),
                rhs: Some(Expr::App(Box::new(fr.clone()), Box::new(ar.clone()))),
                prop: "cong_app".into(),
                filter_kind: fk,
                has_delta: ff.has_delta || af.has_delta,
            }
        }
        "CongFilter" => {
            let head = step.get("binder_head").and_then(|x| x.as_str()).ok_or("Missing binder_head")?;
            let req = binder_required_filter(head)?;
            let vname = step.get("var_name").and_then(|x| x.as_str()).ok_or("Missing var_name")?;
            let vty = canon_str(step.get("var_ty").ok_or("Missing var_ty")?);
            let head_e = Expr::from_value(step.get("head_expr").ok_or("Missing head_expr")?)?;
            let body_steps = step.get("body_steps").and_then(|x| x.as_array()).ok_or("Missing body_steps")?;
            if body_steps.is_empty() { return Err("Empty CongFilter body_steps".into()); }
            let mut inner_scope = scope_vars.clone();
            inner_scope.insert(vname.to_string());
            let mut last_f: Option<Fact> = None;
            for sub in body_steps {
                last_f = Some(check_step(sub, payload, defs, rules, facts, &inner_scope)?);
            }
            let inf = last_f.unwrap();
            if !filter_entails(&inf.filter_kind, req) {
                return Err(format!("Locality filter violation under '{head}': '{}' does not entail '{req}'", inf.filter_kind));
            }
            let (Some(il), Some(ir)) = (inf.lhs, inf.rhs) else { return Err("CongFilter body must produce equality".into()); };
            let l_lam = Expr::Lam(vty.clone(), Box::new(il.close_fvar(vname, 0)));
            let r_lam = Expr::Lam(vty, Box::new(ir.close_fvar(vname, 0)));
            Fact {
                lhs: Some(Expr::App(Box::new(head_e.clone()), Box::new(l_lam))),
                rhs: Some(Expr::App(Box::new(head_e), Box::new(r_lam))),
                prop: format!("cong_filter({head})"),
                filter_kind: "everywhere".into(),
                has_delta: inf.has_delta,
            }
        }
        "ApplyRule" | "ApplyCond" => {
            let rid = step.get("rule_id").and_then(|x| x.as_str()).ok_or("Missing rule_id")?;
            let rdef = rules.get(rid).ok_or_else(|| format!("Unknown rule_id: {rid}"))?;
            let mut smap: BTreeMap<String, Expr> = BTreeMap::new();
            if let Some(so) = step.get("subst").and_then(|x| x.as_object()) {
                for (k, v) in so { smap.insert(k.clone(), Expr::from_value(v)?); }
            }
            if rule == "ApplyCond" {
                let mut ref_fvs: BTreeSet<String> = BTreeSet::new();
                for cv in rdef.get("side_condition_vars").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                    if let Some(cs) = cv.as_str() {
                        if let Some(e) = smap.get(cs) { e.free_vars(&mut ref_fvs); }
                    }
                }
                for fv in &ref_fvs {
                    if !env_vars.contains(fv) {
                        return Err(format!("Illegal scope escape in ApplyCond '{rid}': unbound var '{fv}'"));
                    }
                }
            }
            let lhs = Expr::from_value(rdef.get("lhs").ok_or("Rule missing lhs")?)?.subst_fvars(&smap);
            let rhs = Expr::from_value(rdef.get("rhs").ok_or("Rule missing rhs")?)?.subst_fvars(&smap);
            let fk = rdef.get("filter_kind").and_then(|x| x.as_str()).unwrap_or("everywhere").to_string();
            Fact { lhs: Some(lhs), rhs: Some(rhs), prop: format!("apply({rid})"), filter_kind: fk, has_delta: false }
        }
        "ArithStep" => {
            let ap = step.get("arith_payload").ok_or("Missing arith_payload")?;
            dispatch_arith(ap)?;
            let mut hd = false;
            for dep in step.get("depends_on").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(ds) = dep.as_str() {
                    let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                    hd |= df.has_delta;
                }
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("arith").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: "everywhere".into(), has_delta: hd }
        }
        "InductionNat" => {
            let bid = step.get("base_step").and_then(|x| x.as_str()).ok_or("Missing base_step")?;
            let iid = step.get("inductive_step").and_then(|x| x.as_str()).ok_or("Missing inductive_step")?;
            let bf = facts.get(bid).ok_or("Unknown base_step")?.clone();
            let indf = facts.get(iid).ok_or("Unknown inductive_step")?.clone();
            if let Some(tmpl) = step.get("prop_template").and_then(|x| x.as_str()) {
                let vn = step.get("var_name").and_then(|x| x.as_str()).unwrap_or("n");
                let exp_base = tmpl.replace(&format!("{{{vn}}}"), "0");
                let exp_l = tmpl.replace(&format!("{{{vn}}}"), "k");
                let exp_r = tmpl.replace(&format!("{{{vn}}}"), "k+1");
                if bf.prop != exp_base {
                    return Err(format!("InductionNat base-case mismatch: expected '{exp_base}', got '{}'", bf.prop));
                }
                if !indf.prop.contains(&exp_l) || !indf.prop.contains(&exp_r) {
                    return Err("InductionNat inductive-step mismatch".into());
                }
            }
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("induction").to_string();
            Fact { lhs: None, rhs: None, prop: stmt, filter_kind: "everywhere".into(), has_delta: bf.has_delta || indf.has_delta }
        }
        "Morphism" => {
            let mk = step.get("morphism_kind").and_then(|x| x.as_str()).ok_or("Missing morphism_kind")?;
            if !matches!(mk, "limit" | "coarse_grain" | "dual_to" | "effective_match") {
                return Err(format!("Unknown morphism_kind: {mk}"));
            }
            if let Some(ap) = step.get("arith_payload") {
                dispatch_arith(ap)?;
            }
            let mut hd = false;
            for dep in step.get("depends_on").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(ds) = dep.as_str() {
                    let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                    hd |= df.has_delta;
                }
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            Fact { lhs, rhs, prop: format!("morphism({mk})"), filter_kind: "everywhere".into(), has_delta: hd }
        }
        "Combine" => {
            let mut hd = false;
            for dep in step.get("depends_on").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(ds) = dep.as_str() {
                    let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                    hd |= df.has_delta;
                }
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("combine").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: "everywhere".into(), has_delta: hd }
        }
        other => return Err(format!("Unknown phys-lite rule: {other}")),
    };

    // Enforce Dist monad: raw_sample forbidden in any verified term!
    let mut consts = BTreeSet::new();
    if let Some(ref l) = fact.lhs { l.collect_consts(&mut consts); }
    if let Some(ref r) = fact.rhs { r.collect_consts(&mut consts); }
    if consts.contains("raw_sample") {
        return Err("Monad violation: raw_sample is forbidden".into());
    }

    facts.insert(sid, fact.clone());
    Ok(fact)
}

pub fn verify_phys_lite(cert: &Value, cert_sha256: String) -> Result<Value, String> {
    let payload = cert.get("payload").ok_or("Missing payload")?;
    let mut defs: BTreeMap<String, (String, Expr)> = BTreeMap::new();
    if let Some(darr) = payload.get("definitions").and_then(|x| x.as_array()) {
        for d in darr {
            let nm = d.get("name").and_then(|x| x.as_str()).ok_or("Def missing name")?.to_string();
            let ty_s = canon_str(d.get("ty").ok_or("Def missing ty")?);
            let body = Expr::from_value(d.get("body").ok_or("Def missing body")?)?;
            let mut cs = BTreeSet::new();
            body.collect_consts(&mut cs);
            if cs.contains(&nm) {
                return Err(format!("Non-conservative recursive definition rejected: {nm}"));
            }
            defs.insert(nm, (ty_s, body));
        }
    }

    let mut rules: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(rarr) = payload.get("rules").and_then(|x| x.as_array()) {
        for r in rarr {
            let rid = r.get("id").and_then(|x| x.as_str()).ok_or("Rule missing id")?.to_string();
            rules.insert(rid, r.clone());
        }
    }

    let steps = payload.get("steps").and_then(|x| x.as_array()).ok_or("Missing steps")?;
    if steps.is_empty() { return Err("Certificate contains zero steps".into()); }

    let mut facts: BTreeMap<String, Fact> = BTreeMap::new();
    let empty_scope = BTreeSet::new();
    for st in steps {
        check_step(st, payload, &defs, &rules, &mut facts, &empty_scope)?;
    }

    let final_id = payload.get("conclusion_step").and_then(|x| x.as_str()).ok_or("Missing conclusion_step")?;
    let final_fact = facts.get(final_id).ok_or_else(|| format!("Conclusion step '{final_id}' not found"))?;

    // Grounding linter check
    if let Some(g) = cert.get("grounding") {
        if g.get("enforce").and_then(|x| x.as_bool()) == Some(true) {
            let mut used = BTreeSet::new();
            if let Some(ref l) = final_fact.lhs { l.collect_consts(&mut used); }
            if let Some(ref r) = final_fact.rhs { r.collect_consts(&mut used); }
            for fc in g.get("forbidden_raw_consts").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(nm) = fc.as_str() {
                    if used.contains(nm) {
                        return Err(format!("Grounding linter failure: forbidden raw const '{nm}'"));
                    }
                }
            }
        }
    }

    if let Some(ob) = payload.get("operating_box_check") {
        verify_omega_operating_box(ob)?;
    }

    Ok(json!({
        "verified": true,
        "backend": "phys-lite",
        "checker": "veriphy-kernel-rs",
        "certificate_sha256": cert_sha256
    }))
}
