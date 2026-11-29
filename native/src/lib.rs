use num_traits::Float;
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
mod simd;
use std::sync::OnceLock;

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
fn pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        let available=std::thread::available_parallelism().map(|n|n.get()).unwrap_or(1);
        let n=std::env::var("RAYON_NUM_THREADS").ok().and_then(|s|s.parse::<usize>().ok())
            .filter(|n|*n>0).unwrap_or(available.min(8)).min(available.max(1));
        rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("thread pool")
    })
}

#[pyfunction]
fn simd_features() -> Vec<&'static str> { simd::available() }
#[pyfunction]
fn native_threads() -> usize { pool().current_num_threads() }
#[pyfunction]
fn gd_f32(mut x: PyReadwriteArray1<'_,f32>,g:PyReadonlyArray1<'_,f32>,lr:f32,wd:f32,isa:&str)->PyResult<()> {
    simd::gd32(x.as_slice_mut()?,g.as_slice()?,lr,wd,isa).map_err(PyValueError::new_err)
}
#[pyfunction]
fn gd_f64(mut x: PyReadwriteArray1<'_,f64>,g:PyReadonlyArray1<'_,f64>,lr:f64,wd:f64,isa:&str)->PyResult<()> {
    simd::gd64(x.as_slice_mut()?,g.as_slice()?,lr,wd,isa).map_err(PyValueError::new_err)
}

// One fused pass through contiguous parameter, gradient and state buffers.
// No allocations or Python callbacks in the inner loop.
#[inline(always)]
fn update<T: Float, const KIND: u8>(x: &mut T, g: T, m: &mut T, v: &mut T, u: &mut T,
                    lr: T, b1: T, b2: T, eps: T, wd: T,
                    c1: T, c2: T, rect: T) {
    let one = T::one();
    let zero = T::zero();
    let sign = |z: T| if z > zero { one } else if z < zero { -one } else { zero };
    let mut grad = g;
    if KIND == 8 || KIND == 12 { *x = *x * (one - lr * wd); }
    else { grad = grad + wd * *x; }
    let d = match KIND {
        0 => grad,
        1 | 2 => { *m = b1 * *m + grad; *m },
        3 => { *v = *v + grad * grad; grad / (v.sqrt() + eps) },
        4 => { *v = b2 * *v + (one-b2)*grad*grad; grad / (v.sqrt()+eps) },
        5 => {
            *v = b2 * *v + (one-b2)*grad*grad;
            let d = (*u+eps).sqrt() / (*v+eps).sqrt() * grad;
            *u = b2 * *u + (one-b2)*d*d; d
        },
        9 => {
            *m = b1 * *m + (one-b1)*grad;
            *v = (b2 * *v).max(grad.abs());
            (*m/c1) / (*v+eps)
        },
        13 => sign(grad),
        12 => {
            let d = sign(b1 * *m + (one-b1)*grad);
            *m = b2 * *m + (one-b2)*grad; d
        },
        _ => {
            *m = b1 * *m + (one-b1)*grad;
            *v = b2 * *v + (one-b2)*grad*grad;
            let mh = *m/c1;
            if KIND == 14 { *u = (*u).max(*v); }
            let denom = ((if KIND == 14 { *u } else { *v })/c2).sqrt()+eps;
            match KIND {
                10 => (b1*mh+(one-b1)*grad/c1)/denom,
                11 => if rect > zero { rect*mh/denom } else { mh },
                _ => mh/denom,
            }
        }
    };
    *x = *x - lr*d;
}

#[allow(clippy::too_many_arguments)]
fn run<T: Float + Send + Sync, const KIND: u8>(x: &mut [T], g: &[T], m: &mut [T],
    v: &mut [T], u: &mut [T], lr: T, b1: T, b2: T, eps: T, wd: T,
    c1: T, c2: T, rect: T) {
    // Compile a specialized loop per method, removing inner-loop dispatch.
    if KIND == 0 {
        for (xi, &gi) in x.iter_mut().zip(g) {
            *xi = *xi - lr * (gi + wd * *xi);
        }
    } else if x.len() >= 262144 {
        pool().install(|| (x.par_iter_mut(),g.par_iter(),m.par_iter_mut(),v.par_iter_mut(),u.par_iter_mut())
            .into_par_iter().for_each(|(x,&g,m,v,u)| {
                update::<T,KIND>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect)
            }));
    } else {
        for i in 0..x.len() {
            update::<T,KIND>(&mut x[i],g[i],&mut m[i],&mut v[i],&mut u[i],
                             lr,b1,b2,eps,wd,c1,c2,rect);
        }
    }
}

macro_rules! step {
    ($name:ident, $t:ty) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $name(mut x: PyReadwriteArray1<'_, $t>, g: PyReadonlyArray1<'_, $t>,
            mut m: PyReadwriteArray1<'_, $t>, mut v: PyReadwriteArray1<'_, $t>,
            mut u: PyReadwriteArray1<'_, $t>, kind: u8, lr: $t, b1: $t, b2: $t,
            eps: $t, wd: $t, c1: $t, c2: $t, rect: $t) -> PyResult<()> {
            let x = x.as_slice_mut()?;
            let g = g.as_slice()?;
            let m = m.as_slice_mut()?;
            let v = v.as_slice_mut()?;
            let u = u.as_slice_mut()?;
            let n = x.len();
            if [g.len(),m.len(),v.len(),u.len()].iter().any(|&len| len != n)
                || kind > 14 || kind == 6 {
                return Err(PyValueError::new_err("incompatible buffers or optimizer"));
            }
            match kind {
                0 => run::<$t,0>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                1 => run::<$t,1>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                2 => run::<$t,2>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                3 => run::<$t,3>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                4 => run::<$t,4>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                5 => run::<$t,5>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                7 => run::<$t,7>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                8 => run::<$t,8>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                9 => run::<$t,9>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                10 => run::<$t,10>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                11 => run::<$t,11>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                12 => run::<$t,12>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                13 => run::<$t,13>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                14 => run::<$t,14>(x,g,m,v,u,lr,b1,b2,eps,wd,c1,c2,rect),
                _ => unreachable!(),
            }
            Ok(())
        }
    };
}
step!(step_f32, f32);
step!(step_f64, f64);

#[pymodule]
fn optimization_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(step_f32, module)?)?;
    module.add_function(wrap_pyfunction!(step_f64, module)?)?;
    module.add_function(wrap_pyfunction!(gd_f32, module)?)?;
    module.add_function(wrap_pyfunction!(gd_f64, module)?)?;
    module.add_function(wrap_pyfunction!(simd_features, module)?)?;
    module.add_function(wrap_pyfunction!(native_threads, module)?)?;
    Ok(())
}
