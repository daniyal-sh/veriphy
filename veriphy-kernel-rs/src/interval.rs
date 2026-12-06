//! Exact outward-rounded rational interval arithmetic (`RInterval`) over `BigRational`.
//! Mirrors `veriphy_kernel/arith_cert.py` with zero floating-point rounding inside proofs.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde_json::Value;
use std::str::FromStr;

pub fn parse_rat(v: &Value) -> Result<BigRational, String> {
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

pub fn parse_rat_str(s: &str) -> Result<BigRational, String> {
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

pub fn pow10_bigint(k: u32) -> BigInt {
    BigInt::from(10u32).pow(k)
}

pub fn factorial_bigint(n: u32) -> BigInt {
    let mut acc = BigInt::one();
    for i in 2..=n {
        acc *= BigInt::from(i);
    }
    acc
}

pub fn rat_pow_uint(q: &BigRational, n: u32) -> BigRational {
    let mut acc = BigRational::one();
    for _ in 0..n {
        acc *= q;
    }
    acc
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RInterval {
    pub lo: BigRational,
    pub hi: BigRational,
}

impl RInterval {
    pub fn new(lo: BigRational, hi: BigRational) -> Result<Self, String> {
        if lo > hi {
            return Err(format!("Invalid interval: lo ({lo}) > hi ({hi})"));
        }
        Ok(Self { lo, hi })
    }

    pub fn point(x: BigRational) -> Self {
        Self { lo: x.clone(), hi: x }
    }

    pub fn from_int(i: i64) -> Self {
        Self::point(BigRational::from_integer(BigInt::from(i)))
    }

    pub fn from_value(v: &Value) -> Result<Self, String> {
        let lo = parse_rat(v.get("lo").ok_or("Missing interval 'lo'")?)?;
        let hi = parse_rat(v.get("hi").ok_or("Missing interval 'hi'")?)?;
        Self::new(lo, hi)
    }

    pub fn contains_zero(&self) -> bool {
        let z = BigRational::zero();
        self.lo <= z && z <= self.hi
    }

    pub fn strictly_positive(&self) -> bool {
        self.lo > BigRational::zero()
    }

    pub fn abs_max(&self) -> BigRational {
        let a = self.lo.abs();
        let b = self.hi.abs();
        if a >= b { a } else { b }
    }

    pub fn outward_round(&self, prec_digits: u32) -> Self {
        let scale = BigRational::from_integer(pow10_bigint(prec_digits));
        let lo_num = (&self.lo * &scale).floor().to_integer();
        let hi_num = (&self.hi * &scale).ceil().to_integer();
        let den = pow10_bigint(prec_digits);
        Self {
            lo: BigRational::new(lo_num, den.clone()),
            hi: BigRational::new(hi_num, den),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        Self { lo: &self.lo + &other.lo, hi: &self.hi + &other.hi }
    }

    pub fn sub(&self, other: &Self) -> Self {
        Self { lo: &self.lo - &other.hi, hi: &self.hi - &other.lo }
    }

    pub fn neg(&self) -> Self {
        Self { lo: -&self.hi, hi: -&self.lo }
    }

    pub fn mul(&self, other: &Self) -> Self {
        let p = [
            &self.lo * &other.lo,
            &self.lo * &other.hi,
            &self.hi * &other.lo,
            &self.hi * &other.hi,
        ];
        let mut mn = p[0].clone();
        let mut mx = p[0].clone();
        for x in &p[1..] {
            if *x < mn { mn = x.clone(); }
            if *x > mx { mx = x.clone(); }
        }
        Self { lo: mn, hi: mx }
    }

    pub fn div(&self, other: &Self) -> Result<Self, String> {
        if other.contains_zero() {
            return Err("Interval division by interval containing zero".to_string());
        }
        let one = BigRational::one();
        let inv = Self { lo: &one / &other.hi, hi: &one / &other.lo };
        Ok(self.mul(&inv))
    }

    pub fn pow_int(&self, n: i32) -> Result<Self, String> {
        if n == 0 {
            return Ok(Self::from_int(1));
        }
        if n < 0 {
            let pos = self.pow_int(-n)?;
            return Self::from_int(1).div(&pos);
        }
        let nu = n as u32;
        if nu % 2 == 1 {
            return Ok(Self { lo: rat_pow_uint(&self.lo, nu), hi: rat_pow_uint(&self.hi, nu) });
        }
        let z = BigRational::zero();
        if self.lo >= z {
            Ok(Self { lo: rat_pow_uint(&self.lo, nu), hi: rat_pow_uint(&self.hi, nu) })
        } else if self.hi <= z {
            Ok(Self { lo: rat_pow_uint(&self.hi, nu), hi: rat_pow_uint(&self.lo, nu) })
        } else {
            Ok(Self { lo: z, hi: rat_pow_uint(&self.abs_max(), nu) })
        }
    }
}

pub fn sqrt_fraction_interval(q: &BigRational, prec_digits: u32) -> Result<RInterval, String> {
    if q.is_negative() {
        return Err(format!("sqrt of negative rational: {q}"));
    }
    if q.is_zero() {
        return Ok(RInterval::from_int(0));
    }
    let scale = pow10_bigint(prec_digits);
    let p = q.numer();
    let r = q.denom();
    let target = p * r * &scale * &scale;
    let m = target.sqrt();
    let denom = r * &scale;
    let lo = BigRational::new(m.clone(), denom.clone());
    let hi = if &m * &m == target {
        lo.clone()
    } else {
        BigRational::new(m + BigInt::one(), denom)
    };
    RInterval::new(lo, hi)
}

pub fn sqrt_interval(iv: &RInterval, prec_digits: u32) -> Result<RInterval, String> {
    if iv.lo.is_negative() {
        return Err("Interval sqrt requires lo >= 0".to_string());
    }
    let a = sqrt_fraction_interval(&iv.lo, prec_digits)?;
    let b = sqrt_fraction_interval(&iv.hi, prec_digits)?;
    RInterval::new(a.lo, b.hi)
}

fn atan_recip_interval(k: i64, terms: u32) -> RInterval {
    let mut total = BigRational::zero();
    let mut k_pow = BigRational::from_integer(BigInt::from(k));
    let k_sq = BigRational::from_integer(BigInt::from(k * k));
    let mut lo = BigRational::from_integer(BigInt::from(-10));
    let mut hi = BigRational::from_integer(BigInt::from(10));
    for j in 0..terms {
        let term = BigRational::new(BigInt::one(), BigInt::from(2 * j + 1)) / &k_pow;
        if j % 2 == 0 {
            total += term;
            hi = total.clone();
        } else {
            total -= term;
            lo = total.clone();
        }
        k_pow *= &k_sq;
    }
    RInterval { lo, hi }
}

pub fn pi_interval(terms: u32, prec_digits: u32) -> RInterval {
    let a5 = atan_recip_interval(5, terms);
    let a239 = atan_recip_interval(239, std::cmp::max(10, terms / 2));
    RInterval::from_int(16).mul(&a5).sub(&RInterval::from_int(4).mul(&a239)).outward_round(prec_digits)
}

fn cos_point_interval(x: &BigRational, terms: u32, prec_digits: u32) -> RInterval {
    let x2 = RInterval::point(x * x).outward_round(prec_digits + 8);
    let mut res = RInterval::from_int(0);
    let mut cur = RInterval::from_int(1);
    let mut fact = BigInt::one();
    for k in 0..terms {
        if k > 0 {
            cur = cur.mul(&x2).outward_round(prec_digits + 8);
            fact *= BigInt::from((2 * k - 1) * (2 * k));
        }
        let sign = if k % 2 == 0 { BigInt::one() } else { -BigInt::one() };
        let term = cur.mul(&RInterval::point(BigRational::new(sign, fact.clone())));
        res = res.add(&term).outward_round(prec_digits + 8);
    }
    let rem_deg = 2 * terms;
    let rem = rat_pow_uint(&x.abs(), rem_deg) / BigRational::from_integer(factorial_bigint(rem_deg));
    let neg1 = BigRational::from_integer(BigInt::from(-1));
    let pos1 = BigRational::one();
    let lo = if &res.lo - &rem > neg1 { &res.lo - &rem } else { neg1 };
    let hi = if &res.hi + &rem < pos1 { &res.hi + &rem } else { pos1 };
    RInterval { lo, hi }.outward_round(prec_digits)
}

pub fn cos_interval(iv_in: &RInterval, terms: u32, prec_digits: u32) -> RInterval {
    let iv = iv_in.outward_round(prec_digits);
    let pi_iv = pi_interval(20, prec_digits);
    let zero = BigRational::zero();
    let neg1 = BigRational::from_integer(BigInt::from(-1));
    let pos1 = BigRational::one();
    if iv.lo >= zero && iv.hi <= pi_iv.lo {
        let c_hi = cos_point_interval(&iv.lo, terms, prec_digits);
        let c_lo = cos_point_interval(&iv.hi, terms, prec_digits);
        let lo = if c_lo.lo > neg1 { c_lo.lo } else { neg1 };
        let hi = if c_hi.hi < pos1 { c_hi.hi } else { pos1 };
        return RInterval { lo, hi }.outward_round(prec_digits);
    }
    let x2 = iv.pow_int(2).unwrap().outward_round(prec_digits + 6);
    let mut res = RInterval::from_int(0);
    let mut cur = RInterval::from_int(1);
    let mut fact = BigInt::one();
    for k in 0..terms {
        if k > 0 {
            cur = cur.mul(&x2).outward_round(prec_digits + 6);
            fact *= BigInt::from((2 * k - 1) * (2 * k));
        }
        let sign = if k % 2 == 0 { BigInt::one() } else { -BigInt::one() };
        let term = cur.mul(&RInterval::point(BigRational::new(sign, fact.clone())));
        res = res.add(&term).outward_round(prec_digits + 6);
    }
    let rem_deg = 2 * terms;
    let rem = rat_pow_uint(&iv.abs_max(), rem_deg) / BigRational::from_integer(factorial_bigint(rem_deg));
    let lo = if &res.lo - &rem > neg1 { &res.lo - &rem } else { neg1 };
    let hi = if &res.hi + &rem < pos1 { &res.hi + &rem } else { pos1 };
    RInterval { lo, hi }.outward_round(prec_digits)
}

pub fn exp_interval(iv: &RInterval, prec_digits: u32) -> RInterval {
    let n_terms = 22u32;
    let mut res = RInterval::from_int(0);
    let mut cur = RInterval::from_int(1);
    let mut fact = BigInt::one();
    for j in 0..n_terms {
        if j > 0 {
            cur = cur.mul(iv).outward_round(prec_digits + 6);
            fact *= BigInt::from(j);
        }
        res = res.add(&cur.mul(&RInterval::point(BigRational::new(BigInt::one(), fact.clone())))).outward_round(prec_digits + 6);
    }
    let m_ceil = iv.hi.ceil().to_integer().to_i64().unwrap_or(0).max(0) as u32;
    let three_pow = BigRational::from_integer(BigInt::from(3u32).pow(m_ceil));
    let rem = three_pow * rat_pow_uint(&iv.abs_max(), n_terms) / BigRational::from_integer(factorial_bigint(n_terms));
    RInterval { lo: &res.lo - &rem, hi: &res.hi + &rem }.outward_round(prec_digits)
}
