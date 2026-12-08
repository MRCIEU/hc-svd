//! The default number of threads: one per physical core that the process may use. Dense and
//! sparse products gain little or nothing from a core's second hardware thread, and on a
//! 2 x 64-core AMD EPYC 9534 machine hcsvd was slower with 256 threads than with 128, and gpca
//! no faster.

use std::collections::HashSet;
use std::fs;

/// Physical cores among the CPUs this process may run on (Linux: its affinity mask, and at
/// most the CPU quota that `available_parallelism` reports); elsewhere, or if the topology
/// can't be read, the logical CPUs from `available_parallelism`.
pub fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    physical_cores().map_or(logical, |p| p.clamp(1, logical))
}

/// Linux: distinct (package, core) pairs among the CPUs in the affinity mask.
fn physical_cores() -> Option<usize> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    let mut cores = HashSet::new();
    for cpu in cpu_list(list)? {
        let read = |f: &str| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}"))
                .ok()
                .map(|s| s.trim().to_string())
        };
        cores.insert((read("physical_package_id")?, read("core_id")?));
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// A Linux CPU list ("0-63,128-191", "3").
fn cpu_list(s: &str) -> Option<Vec<usize>> {
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => v.extend(a.trim().parse::<usize>().ok()?..=b.trim().parse().ok()?),
            None => v.push(part.trim().parse().ok()?),
        }
    }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists() {
        assert_eq!(cpu_list("3"), Some(vec![3]));
        assert_eq!(cpu_list("0-2,8,10-11\n"), Some(vec![0, 1, 2, 8, 10, 11]));
        assert_eq!(cpu_list("0-x"), None);
    }

    #[test]
    fn default_is_between_one_and_the_logical_cpus() {
        let t = default_threads();
        assert!(t >= 1 && t <= std::thread::available_parallelism().unwrap().get());
    }
}
