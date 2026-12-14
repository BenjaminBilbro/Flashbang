use crate::backend::Backend;
use nvml_wrapper::{
    Nvml,
    enum_wrappers::device::{Clock, TemperatureSensor},
};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use sysinfo::{Pid, ProcessesToUpdate, System};

pub async fn run(backend: Arc<Backend>) {
    let mut system = System::new();
    let nvml = Nvml::init().ok();
    let mut clock = tokio::time::interval(Duration::from_millis(250));
    loop {
        clock.tick().await;
        if !backend.watched() {
            continue;
        }
        let engine = backend.lock().engine.clone();
        let pid = engine["pid"].as_u64().map(|n| Pid::from_u32(n as u32));
        system.refresh_cpu_usage();
        system.refresh_memory();
        let frontend = Pid::from_u32(std::process::id());
        let mut pids = vec![frontend];
        if let Some(pid) = pid {
            pids.push(pid);
        }
        system.refresh_processes(ProcessesToUpdate::Some(&pids), true);
        let mut gpus = Vec::new();
        if let Some(nvml) = &nvml {
            for index in 0..nvml.device_count().unwrap_or(0) {
                let Ok(device) = nvml.device_by_index(index) else {
                    continue;
                };
                let Ok(memory) = device.memory_info() else {
                    continue;
                };
                gpus.push(json!({"name":device.name().unwrap_or_default(), "util":device.utilization_rates().map(|u| u.gpu).unwrap_or(0),
                    "mem_used":memory.used,"mem_total":memory.total,"pci":device.pci_info().map(|p| p.bus_id).unwrap_or_default(),
                    "display_active":device.is_display_active().ok(),
                    "power":device.power_usage().unwrap_or(0) as f64 / 1000., "power_limit":device.power_management_limit().unwrap_or(0) as f64 / 1000.,
                    "temp":device.temperature(TemperatureSensor::Gpu).unwrap_or(0), "sm_mhz":device.clock_info(Clock::SM).unwrap_or(0)}));
            }
        }
        let process = pid.and_then(|pid| system.process(pid));
        let cores = system.cpus().len().max(1);
        let missed = backend.lock().missed;
        backend.system(json!({"t":crate::unix_nanos() as f64 / 1e9, "cpu":system.global_cpu_usage(), "cores":cores,
            "ram_used":system.total_memory()-system.available_memory(),"ram_total":system.total_memory(),"gpus":gpus,
            "proc_cpu":process.map(|p| p.cpu_usage() / cores as f32).unwrap_or(0.),"proc_rss":process.map(|p| p.memory()).unwrap_or(0),
            "frontend_rss":system.process(frontend).map(|p| p.memory()).unwrap_or(0),
            "backend":backend.up().is_ok(),"engine":engine,"stories":backend.stories.lock().unwrap().is_some(),"telemetry_missed":missed}));
    }
}
