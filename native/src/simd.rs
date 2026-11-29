//! Runtime CPU feature detection. Unaligned loads; scalar tail; no FMA.
#[cfg(target_arch="x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    macro_rules! kernel {
        ($name:ident,$feat:literal,$t:ty,$n:literal,$set:ident,$load:ident,$mul:ident,$add:ident,$sub:ident,$store:ident) => {
            #[target_feature(enable=$feat)]
            pub unsafe fn $name(x:&mut [$t],g:&[$t],lr:$t,wd:$t) {
                let l=$set(lr); let w=$set(wd);
                let end=x.len()/$n*$n;
                for i in (0..end).step_by($n) {
                    let a=$load(x.as_ptr().add(i)); let b=$load(g.as_ptr().add(i));
                    $store(x.as_mut_ptr().add(i),$sub(a,$mul(l,$add(b,$mul(w,a)))));
                }
                for i in end..x.len() { x[i]-=lr*(g[i]+wd*x[i]); }
            }
        };
    }
    kernel!(avx2_f32,"avx2",f32,8,_mm256_set1_ps,_mm256_loadu_ps,_mm256_mul_ps,_mm256_add_ps,_mm256_sub_ps,_mm256_storeu_ps);
    kernel!(avx2_f64,"avx2",f64,4,_mm256_set1_pd,_mm256_loadu_pd,_mm256_mul_pd,_mm256_add_pd,_mm256_sub_pd,_mm256_storeu_pd);
    kernel!(avx512_f32,"avx512f",f32,16,_mm512_set1_ps,_mm512_loadu_ps,_mm512_mul_ps,_mm512_add_ps,_mm512_sub_ps,_mm512_storeu_ps);
    kernel!(avx512_f64,"avx512f",f64,8,_mm512_set1_pd,_mm512_loadu_pd,_mm512_mul_pd,_mm512_add_pd,_mm512_sub_pd,_mm512_storeu_pd);
}

#[cfg(target_arch="aarch64")]
mod arm {
    use std::arch::aarch64::*;
    #[target_feature(enable="neon")]
    pub unsafe fn neon_f32(x:&mut [f32],g:&[f32],lr:f32,wd:f32) {
        let l=vdupq_n_f32(lr); let w=vdupq_n_f32(wd); let end=x.len()/4*4;
        for i in (0..end).step_by(4) {
            let a=vld1q_f32(x.as_ptr().add(i)); let b=vld1q_f32(g.as_ptr().add(i));
            vst1q_f32(x.as_mut_ptr().add(i),vsubq_f32(a,vmulq_f32(l,vaddq_f32(b,vmulq_f32(w,a)))));
        }
        for i in end..x.len() { x[i]-=lr*(g[i]+wd*x[i]); }
    }
    #[target_feature(enable="neon")]
    pub unsafe fn neon_f64(x:&mut [f64],g:&[f64],lr:f64,wd:f64) {
        let l=vdupq_n_f64(lr); let w=vdupq_n_f64(wd); let end=x.len()/2*2;
        for i in (0..end).step_by(2) {
            let a=vld1q_f64(x.as_ptr().add(i)); let b=vld1q_f64(g.as_ptr().add(i));
            vst1q_f64(x.as_mut_ptr().add(i),vsubq_f64(a,vmulq_f64(l,vaddq_f64(b,vmulq_f64(w,a)))));
        }
        for i in end..x.len() { x[i]-=lr*(g[i]+wd*x[i]); }
    }
}
pub fn available()->Vec<&'static str> {
    #[allow(unused_mut)]
    let mut features=vec!["scalar"];
    #[cfg(target_arch="x86_64")] {
        if std::is_x86_feature_detected!("avx2") { features.push("avx2"); }
        if std::is_x86_feature_detected!("avx512f") { features.push("avx512"); }
    }
    #[cfg(target_arch="aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") { features.push("neon"); }
    features
}
macro_rules! dispatch {
    ($name:ident,$t:ty,$avx2:ident,$avx512:ident,$neon:ident) => {
        pub fn $name(x:&mut [$t],g:&[$t],lr:$t,wd:$t,isa:&str)->Result<(), &'static str> {
            if x.len()!=g.len() { return Err("shape mismatch"); }
            let features=available();
            let chosen=if isa=="auto" { *features.last().unwrap() } else { isa };
            if !features.contains(&chosen) { return Err("requested SIMD ISA unavailable"); }
            #[cfg(target_arch="x86_64")] {
                if chosen=="avx512" { unsafe { x86::$avx512(x,g,lr,wd) }; return Ok(()); }
                if chosen=="avx2" { unsafe { x86::$avx2(x,g,lr,wd) }; return Ok(()); }
            }
            #[cfg(target_arch="aarch64")]
            if chosen=="neon" { unsafe { arm::$neon(x,g,lr,wd) }; return Ok(()); }
            for (a,&b) in x.iter_mut().zip(g) { *a-=lr*(b+wd**a); }
            Ok(())
        }
    };
}
dispatch!(gd32,f32,avx2_f32,avx512_f32,neon_f32);
dispatch!(gd64,f64,avx2_f64,avx512_f64,neon_f64);
