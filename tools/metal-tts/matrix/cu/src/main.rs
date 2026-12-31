use cubecl::{
    client::Client,
    prelude::{CubeElement, Scalar},
    std::tensor::TensorHandle,
    wgpu::{RuntimeOptions, Vulkan, WgpuBackend, WgpuDevice, try_init_setup},
};
use cubek_matmul::{Matmul, MatmulStrategy, PlainTensor, StoredTensor};
use half::f16;
use std::time::Instant;

const CASES: [(usize, usize, usize); 5] = [
    (1, 1024, 1024),
    (22, 2048, 1024),
    (126, 6144, 1024),
    (126, 1024, 3072),
    (126, 8200, 1024),
];
const REPS: usize = 20;
const BATCHES: usize = 7;

fn main() {
    let selector = WgpuDevice::default().on(WgpuBackend::Vulkan);
    let setup =
        try_init_setup::<Vulkan>(&selector, RuntimeOptions::with_tasks_max(Some(32)).unwrap())
            .expect("Vulkan initialization failed");
    let info = setup.adapter.get_info();
    let client = cubecl::Device::Wgpu(selector).client();
    println!(
        "adapter={} type={:?} backend={:?} driver={} {} runtime={}",
        info.name,
        info.device_type,
        info.backend,
        info.driver,
        info.driver_info,
        client.name()
    );
    assert_eq!(setup.backend, wgpu::Backend::Vulkan);
    assert_eq!(info.backend, wgpu::Backend::Vulkan);
    assert!(matches!(
        info.device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    ));
    assert_eq!(client.name(), "wgpu<spirv>", "refusing shader fallback");
    assert!(setup.device.features().contains(wgpu::Features::SHADER_F16));
    for (m, n, k) in CASES {
        bench(&client, m, n, k);
    }
}

fn bench(client: &Client, m: usize, n: usize, k: usize) {
    println!("M={m} N={n} K={k}");
    let x: Vec<_> = (0..m * k)
        .map(|i| f16::from_f32((((i * 7 + i / 127) % 97) as f32 - 48.) / 128.))
        .collect();
    let w: Vec<_> = (0..n * k)
        .map(|i| f16::from_f32((((i * 13 + i / 101) % 101) as f32 - 50.) / 128.))
        .collect();
    let h = f16::elem_type_native();
    let f = f32::elem_type_native();
    let lhs = TensorHandle::new_contiguous([m, k], client.create_from_slice(f16::as_bytes(&x)), h);
    // W[N,K] has contiguous K. Only the view changes to [K,N].
    let rhs = TensorHandle::new(
        client.create_from_slice(f16::as_bytes(&w)),
        [k, n],
        [1, k],
        h,
    );
    let y = client.empty(m * n * 4);
    let out = TensorHandle::new_contiguous([m, n], y.clone(), f);
    let lhs = StoredTensor::plain(PlainTensor::new(lhs.binding(), h));
    let rhs = StoredTensor::plain(PlainTensor::new(rhs.binding(), h));
    let out = PlainTensor::new(out.binding(), f);
    let op = Matmul::new(MatmulStrategy::Heuristic);
    let dispatch = || {
        op.execute(client, lhs.clone(), rhs.clone(), out.clone())
            .expect("CubeK matmul")
    };
    let wait = || pollster::block_on(client.sync()).expect("GPU completion");
    for _ in 0..3 {
        dispatch();
    }
    wait();
    let mut ms = [0.; BATCHES];
    for sample in &mut ms {
        let start = Instant::now();
        for _ in 0..REPS {
            dispatch();
        }
        wait();
        *sample = start.elapsed().as_secs_f64() * 1000. / REPS as f64;
    }
    let bytes = client.read_one(y).expect("read Y");
    let result = f32::from_bytes(&bytes);
    assert_eq!(result.len(), m * n);
    assert!(result.iter().all(|v| v.is_finite()));
    let mut max_err = 0.0_f32;
    for (r, c) in [(0, 0), (m / 2, n / 2), (m - 1, n - 1), (0, n - 1)] {
        let reference: f32 = (0..k)
            .map(|j| x[r * k + j].to_f32() * w[c * k + j].to_f32())
            .sum();
        let actual = result[r * n + c];
        let err = (actual - reference).abs();
        println!("  ({r},{c}) ref={reference:.9} gpu={actual:.9} abs={err:.9}");
        max_err = max_err.max(err);
    }
    println!("  ms/dispatch={ms:.6?}");
    ms.sort_by(f64::total_cmp);
    println!(
        "RESULT {m} {n} {k} median_ms={:.6} max_abs={max_err:.9}",
        ms[BATCHES / 2]
    );
    assert!(max_err <= 1e-5, "incorrect result");
}
