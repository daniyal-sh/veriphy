//! Full term-level `phys-lite` locally-nameless proof certificate checker in Rust.
//! Independently replays Refl, Sym, Trans, Beta, LetExpand, UnfoldDef, CongApp,
//! CongFilter, ApplyRule (simultaneous subst), ApplyCond (scope-escape + structured Ω predicate),
//! ArithStep, InductionNat (structural check), Morphism, Combine (premise-bound), Grounding,
//! De Bruijn rule-authentication trust boundary, and strict Ω box predicate binding!

use crate::arith::{dispatch_arith, verify_omega_operating_box};
use crate::interval::parse_rat;
use num_rational::BigRational;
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
            for (k, val) in m {
                bm.insert(k.as_str(), val);
            }
            let ps: Vec<String> = bm
                .into_iter()
                .map(|(k, val)| format!("{}:{}", serde_json::to_string(k).unwrap(), canon_str(val)))
                .collect();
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

fn app2(op: &Expr, x: &Expr, y: &Expr) -> Expr {
    Expr::App(Box::new(Expr::App(Box::new(op.clone()), Box::new(x.clone()))), Box::new(y.clone()))
}

fn matches_kernel_builtin_rule(rdef: &Value) -> bool {
    let (Ok(lhs), Ok(rhs)) = (
        rdef.get("lhs").ok_or(()).and_then(|v| Expr::from_value(v).map_err(|_| ())),
        rdef.get("rhs").ok_or(()).and_then(|v| Expr::from_value(v).map_err(|_| ())),
    ) else {
        return false;
    };
    let ty_real = canon_str(&json!({"kind": "Real"}));
    let bin_ty = canon_str(&json!({
        "kind": "Fn",
        "args": [
            {"kind": "Real"},
            {"kind": "Fn", "args": [{"kind": "Real"}, {"kind": "Real"}]}
        ]
    }));
    let add_c = Expr::Const("add".into(), bin_ty.clone());
    let sub_c = Expr::Const("sub".into(), bin_ty.clone());
    let mul_c = Expr::Const("mul".into(), bin_ty.clone());
    let div_c = Expr::Const("div".into(), bin_ty);
    let zero_c = Expr::Const("num_0_1".into(), ty_real.clone());
    let one_c = Expr::Const("num_1_1".into(), ty_real.clone());
    let a = Expr::FVar("a".into(), ty_real.clone());
    let b = Expr::FVar("b".into(), ty_real.clone());
    let c = Expr::FVar("c".into(), ty_real);

    let builtins = [
        (app2(&add_c, &a, &b), app2(&add_c, &b, &a)),
        (app2(&add_c, &app2(&add_c, &a, &b), &c), app2(&add_c, &a, &app2(&add_c, &b, &c))),
        (app2(&add_c, &a, &zero_c), a.clone()),
        (app2(&mul_c, &a, &b), app2(&mul_c, &b, &a)),
        (app2(&mul_c, &app2(&mul_c, &a, &b), &c), app2(&mul_c, &a, &app2(&mul_c, &b, &c))),
        (app2(&mul_c, &a, &one_c), a.clone()),
        (app2(&mul_c, &a, &zero_c), zero_c.clone()),
        (app2(&mul_c, &a, &app2(&add_c, &b, &c)), app2(&add_c, &app2(&mul_c, &a, &b), &app2(&mul_c, &a, &c))),
        (app2(&sub_c, &a, &a), zero_c),
        (app2(&div_c, &app2(&mul_c, &a, &b), &b), a),
        (app2(&div_c, &b, &b), one_c),
    ];
    builtins.iter().any(|(bl, br)| *bl == lhs && *br == rhs)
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

#[derive(Clone, Debug)]
struct OmegaPred {
    kind: String,
    var: String,
    bound: Option<BigRational>,
}

#[derive(Clone)]
struct Fact {
    lhs: Option<Expr>,
    rhs: Option<Expr>,
    prop: String,
    filter_kind: String,
    has_delta: bool,
    lifted_omegas: BTreeMap<String, Option<OmegaPred>>,
}

fn merge_omegas(dst: &mut BTreeMap<String, Option<OmegaPred>>, src: &BTreeMap<String, Option<OmegaPred>>) {
    for (k, v) in src {
        dst.insert(k.clone(), v.clone());
    }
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
        for k in fvs.keys() {
            env_vars.insert(k.clone());
        }
    }

    let fact = match rule {
        "Assump" => {
            let bucket = step.get("bucket").and_then(|x| x.as_str()).ok_or("Missing bucket")?;
            if !matches!(bucket, "Delta" | "C" | "Lambda") {
                return Err(format!("Invalid Assump bucket: {bucket}"));
            }
            let status = step.get("status").and_then(|x| x.as_str()).unwrap_or(if bucket == "Delta" { "active" } else { "asserted" });
            if bucket == "Lambda" {
                if !matches!(status, "definitional" | "imported-proven" | "external-ref" | "asserted") {
                    return Err(format!("Invalid Lambda provenance status: {status}"));
                }
                if status == "imported-proven" {
                    return Err(
                        "Trust-boundary violation: Assump in Lambda cannot self-certify as 'imported-proven' without live Lean 4 proof"
                            .to_string(),
                    );
                }
            }
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            let fk = step.get("filter_kind").and_then(|x| x.as_str()).unwrap_or("everywhere").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: fk, has_delta: bucket == "Delta", lifted_omegas: BTreeMap::new() }
        }
        "Refl" => {
            let e = Expr::from_value(step.get("expr").ok_or("Refl missing expr")?)?;
            Fact { lhs: Some(e.clone()), rhs: Some(e), prop: "refl".into(), filter_kind: "everywhere".into(), has_delta: false, lifted_omegas: BTreeMap::new() }
        }
        "Sym" => {
            let ref_id = step.get("from").and_then(|x| x.as_str()).ok_or("Sym missing from")?;
            let rf = facts.get(ref_id).ok_or_else(|| format!("Unknown step '{ref_id}'"))?;
            let (Some(l), Some(r)) = (&rf.lhs, &rf.rhs) else {
                return Err("Sym requires equality".into());
            };
            Fact { lhs: Some(r.clone()), rhs: Some(l.clone()), prop: "sym".into(), filter_kind: rf.filter_kind.clone(), has_delta: rf.has_delta, lifted_omegas: rf.lifted_omegas.clone() }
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
            let mut om = f1.lifted_omegas.clone();
            merge_omegas(&mut om, &f2.lifted_omegas);
            Fact { lhs: f1.lhs.clone(), rhs: f2.rhs.clone(), prop: "trans".into(), filter_kind: fk, has_delta: f1.has_delta || f2.has_delta, lifted_omegas: om }
        }
        "Beta" => {
            let l = Expr::from_value(step.get("lam").ok_or("Beta missing lam")?)?;
            let a = Expr::from_value(step.get("arg").ok_or("Beta missing arg")?)?;
            let Expr::Lam(_, ref body) = l else { return Err("Beta requires Lam".into()); };
            let rhs = body.open_bvar(&a, 0);
            Fact { lhs: Some(Expr::App(Box::new(l), Box::new(a))), rhs: Some(rhs), prop: "beta".into(), filter_kind: "everywhere".into(), has_delta: false, lifted_omegas: BTreeMap::new() }
        }
        "LetExpand" => {
            let le = Expr::from_value(step.get("let_expr").ok_or("LetExpand missing let_expr")?)?;
            let Expr::Let(ref val, ref body) = le else { return Err("LetExpand requires Let".into()); };
            let rhs = body.open_bvar(val, 0);
            Fact { lhs: Some(le), rhs: Some(rhs), prop: "let_expand".into(), filter_kind: "everywhere".into(), has_delta: false, lifted_omegas: BTreeMap::new() }
        }
        "UnfoldDef" => {
            let dn = step.get("def_name").and_then(|x| x.as_str()).ok_or("Missing def_name")?;
            let (ty_s, body) = defs.get(dn).ok_or_else(|| format!("Unknown def '{dn}'"))?;
            Fact { lhs: Some(Expr::Const(dn.to_string(), ty_s.clone())), rhs: Some(body.clone()), prop: "unfold".into(), filter_kind: "everywhere".into(), has_delta: false, lifted_omegas: BTreeMap::new() }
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
            let mut om = ff.lifted_omegas.clone();
            merge_omegas(&mut om, &af.lifted_omegas);
            Fact {
                lhs: Some(Expr::App(Box::new(fl.clone()), Box::new(al.clone()))),
                rhs: Some(Expr::App(Box::new(fr.clone()), Box::new(ar.clone()))),
                prop: "cong_app".into(),
                filter_kind: fk,
                has_delta: ff.has_delta || af.has_delta,
                lifted_omegas: om,
            }
        }
        "CongFilter" => {
            let head = step.get("binder_head").and_then(|x| x.as_str()).ok_or("Missing binder_head")?;
            let req = binder_required_filter(head)?;
            let vname = step.get("var_name").and_then(|x| x.as_str()).ok_or("Missing var_name")?;
            let vty = canon_str(step.get("var_ty").ok_or("Missing var_ty")?);
            let head_e = Expr::from_value(step.get("head_expr").ok_or("Missing head_expr")?)?;
            let body_steps = step.get("body_steps").and_then(|x| x.as_array()).ok_or("Missing body_steps")?;
            if body_steps.is_empty() {
                return Err("Empty CongFilter body_steps".into());
            }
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
            let (Some(il), Some(ir)) = (inf.lhs, inf.rhs) else {
                return Err("CongFilter body must produce equality".into());
            };
            let l_lam = Expr::Lam(vty.clone(), Box::new(il.close_fvar(vname, 0)));
            let r_lam = Expr::Lam(vty, Box::new(ir.close_fvar(vname, 0)));
            Fact {
                lhs: Some(Expr::App(Box::new(head_e.clone()), Box::new(l_lam))),
                rhs: Some(Expr::App(Box::new(head_e), Box::new(r_lam))),
                prop: format!("cong_filter({head})"),
                filter_kind: "everywhere".into(),
                has_delta: inf.has_delta,
                lifted_omegas: inf.lifted_omegas,
            }
        }
        "ApplyRule" | "ApplyCond" => {
            let rid = step.get("rule_id").and_then(|x| x.as_str()).ok_or("Missing rule_id")?;
            let rdef = rules.get(rid).ok_or_else(|| format!("Unknown rule_id: {rid}"))?;
            let r_status = rdef.get("provenance_status").and_then(|x| x.as_str()).unwrap_or("asserted");
            let mut smap: BTreeMap<String, Expr> = BTreeMap::new();
            if let Some(so) = step.get("subst").and_then(|x| x.as_object()) {
                for (k, v) in so {
                    smap.insert(k.clone(), Expr::from_value(v)?);
                }
            }
            let mut omegas: BTreeMap<String, Option<OmegaPred>> = BTreeMap::new();
            if rule == "ApplyCond" {
                let cond_t = rdef.get("side_condition").and_then(|x| x.as_str()).unwrap_or("");
                if cond_t.is_empty() {
                    return Err(format!("ApplyCond rule '{rid}' missing side_condition"));
                }
                let mut ref_fvs: BTreeSet<String> = BTreeSet::new();
                for cv in rdef.get("side_condition_vars").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                    if let Some(cs) = cv.as_str() {
                        if let Some(e) = smap.get(cs) {
                            e.free_vars(&mut ref_fvs);
                        }
                    }
                }
                for fv in &ref_fvs {
                    if !env_vars.contains(fv) {
                        return Err(format!("Illegal scope escape in ApplyCond '{rid}': unbound var '{fv}'"));
                    }
                }
                if step.get("discharge_step").is_none() {
                    let ob_id = step
                        .get("obligation_id")
                        .and_then(|x| x.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| format!("omega:{sid}:{rid}"));
                    let pred = if let Some(rp) = rdef.get("side_condition_pred").and_then(|x| x.as_object()) {
                        let pkind = rp.get("kind").and_then(|x| x.as_str()).ok_or("side_condition_pred missing kind")?.to_string();
                        let pvar = rp.get("var").and_then(|x| x.as_str()).ok_or("side_condition_pred missing var")?.to_string();
                        let inst_var = match smap.get(&pvar) {
                            Some(Expr::FVar(nm, _)) => nm.clone(),
                            _ => pvar,
                        };
                        let bound = rp.get("bound").map(parse_rat).transpose()?;
                        Some(OmegaPred { kind: pkind, var: inst_var, bound })
                    } else {
                        None
                    };
                    omegas.insert(ob_id, pred);
                }
            }
            let lhs = Expr::from_value(rdef.get("lhs").ok_or("Rule missing lhs")?)?.subst_fvars(&smap);
            let rhs = Expr::from_value(rdef.get("rhs").ok_or("Rule missing rhs")?)?.subst_fvars(&smap);
            let fk = rdef.get("filter_kind").and_then(|x| x.as_str()).unwrap_or("everywhere").to_string();
            Fact {
                lhs: Some(lhs),
                rhs: Some(rhs),
                prop: format!("apply({rid})"),
                filter_kind: fk,
                has_delta: r_status == "postulate",
                lifted_omegas: omegas,
            }
        }
        "ArithStep" => {
            let ap = step.get("arith_payload").ok_or("Missing arith_payload")?;
            dispatch_arith(ap)?;
            let mut hd = false;
            let mut om = BTreeMap::new();
            for dep in step.get("depends_on").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(ds) = dep.as_str() {
                    let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                    hd |= df.has_delta;
                    merge_omegas(&mut om, &df.lifted_omegas);
                }
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("arith").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: "everywhere".into(), has_delta: hd, lifted_omegas: om }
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
            let mut om = bf.lifted_omegas;
            merge_omegas(&mut om, &indf.lifted_omegas);
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("induction").to_string();
            Fact { lhs: None, rhs: None, prop: stmt, filter_kind: "everywhere".into(), has_delta: bf.has_delta || indf.has_delta, lifted_omegas: om }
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
            let mut om = BTreeMap::new();
            for dep in step.get("depends_on").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
                if let Some(ds) = dep.as_str() {
                    let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                    hd |= df.has_delta;
                    merge_omegas(&mut om, &df.lifted_omegas);
                }
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            Fact { lhs, rhs, prop: format!("morphism({mk})"), filter_kind: "everywhere".into(), has_delta: hd, lifted_omegas: om }
        }
        "Combine" => {
            let dep_arr = step.get("depends_on").and_then(|x| x.as_array()).ok_or("Combine requires depends_on")?;
            if dep_arr.is_empty() {
                return Err(format!("Combine step '{sid}' requires at least one premise in depends_on"));
            }
            let mut hd = false;
            let mut om = BTreeMap::new();
            let mut dep_facts: Vec<&Fact> = Vec::new();
            for dep in dep_arr {
                let ds = dep.as_str().ok_or("Non-string dep")?;
                let df = facts.get(ds).ok_or_else(|| format!("Unknown dep '{ds}'"))?;
                hd |= df.has_delta;
                merge_omegas(&mut om, &df.lifted_omegas);
                dep_facts.push(df);
            }
            let lhs = step.get("lhs").map(Expr::from_value).transpose()?;
            let rhs = step.get("rhs").map(Expr::from_value).transpose()?;
            if lhs.is_some() && rhs.is_some() && !dep_facts.iter().any(|df| df.lhs == lhs && df.rhs == rhs) {
                return Err(format!("Combine step '{sid}' cannot forge an equality (lhs, rhs) not proved by its premises"));
            }
            let stmt = step.get("statement").and_then(|x| x.as_str()).unwrap_or("combine").to_string();
            Fact { lhs, rhs, prop: stmt, filter_kind: "everywhere".into(), has_delta: hd, lifted_omegas: om }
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
            let prov_status = r.get("provenance_status").and_then(|x| x.as_str()).unwrap_or("asserted");
            if !matches!(prov_status, "definitional" | "imported-proven" | "postulate" | "asserted") {
                return Err(format!("Invalid rule provenance status for {rid}: {prov_status}"));
            }
            if matches!(prov_status, "definitional" | "imported-proven") && !matches_kernel_builtin_rule(r) {
                return Err(format!(
                    "Trust-boundary violation: untrusted certificate cannot self-certify rule '{rid}' as '{prov_status}'"
                ));
            }
            rules.insert(rid, r.clone());
        }
    }

    let steps = payload.get("steps").and_then(|x| x.as_array()).ok_or("Missing steps")?;
    if steps.is_empty() {
        return Err("Certificate contains zero steps".into());
    }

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

    // Strict operating-point Ω box discharge check WITH structured predicate binding!
    if let Some(ob) = payload.get("operating_box_check") {
        verify_omega_operating_box(ob)?;
        for checked in ob.get("obligations").and_then(|x| x.as_array()).unwrap_or(&Vec::new()) {
            let oid = checked.get("id").and_then(|x| x.as_str()).unwrap_or("");
            if let Some(maybe_pred) = final_fact.lifted_omegas.get(oid) {
                let Some(lpred) = maybe_pred else {
                    return Err(format!(
                        "Omega predicate binding error for '{oid}': lifted obligation lacks structured side_condition_pred"
                    ));
                };
                let ckind = checked.get("kind").and_then(|x| x.as_str()).unwrap_or("");
                let cvar = checked.get("var").and_then(|x| x.as_str()).unwrap_or("");
                if lpred.kind != ckind || lpred.var != cvar {
                    return Err(format!(
                        "Omega predicate binding mismatch for '{oid}': lifted ({}, var={}) != box-checked ({ckind}, var={cvar})",
                        lpred.kind, lpred.var
                    ));
                }
                if let Some(ref lb) = lpred.bound {
                    let cb = parse_rat(checked.get("bound").ok_or("Missing bound on box obligation")?)?;
                    if matches!(lpred.kind.as_str(), "lt" | "abs_lt") && cb > *lb {
                        return Err(format!("Omega predicate binding mismatch for '{oid}': box bound {cb} weaker than lifted {lb}"));
                    }
                    if lpred.kind == "gt" && cb < *lb {
                        return Err(format!("Omega predicate binding mismatch for '{oid}': box bound {cb} weaker than lifted {lb}"));
                    }
                }
            }
        }
    }

    Ok(json!({
        "verified": true,
        "backend": "phys-lite",
        "checker": "veriphy-kernel-rs",
        "certificate_sha256": cert_sha256
    }))
}
