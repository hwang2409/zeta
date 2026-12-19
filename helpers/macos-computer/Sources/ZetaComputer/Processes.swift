import Darwin
import Foundation
import ZetaComputerCore

/// The process table from libproc. Only pid, ppid, controlling tty, start time, and
/// executable path are read (data rule); never arguments, environment, or files.
enum Processes {
    static func bsdInfo(_ pid: pid_t) -> proc_bsdinfo? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        return proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size ? info : nil
    }

    /// Start time in seconds; with the pid it names one process generation.
    static func startTime(_ pid: pid_t) -> Double? {
        guard let info = bsdInfo(pid) else { return nil }
        return Double(info.pbi_start_tvsec) + Double(info.pbi_start_tvusec) / 1_000_000
    }

    static func path(_ pid: pid_t) -> String {
        var buffer = [CChar](repeating: 0, count: Int(MAXPATHLEN) * 4)
        let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
        return length > 0 ? String(cString: buffer) : ""
    }

    static func table() -> [ProcInfo] {
        let count = proc_listallpids(nil, 0)
        guard count > 0 else { return [] }
        var pids = [pid_t](repeating: 0, count: Int(count) + 64)
        let filled = proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        guard filled > 0 else { return [] }
        return pids.prefix(Int(filled)).compactMap { pid in
            guard pid > 0, let info = bsdInfo(pid) else { return nil }
            // e_tdev is NODEV (all bits set) when the process has no controlling terminal
            let hasTTY = info.e_tdev != UInt32.max && info.e_tdev != 0
            return ProcInfo(pid: pid, ppid: pid_t(info.pbi_ppid), hasTTY: hasTTY, executablePath: path(pid))
        }
    }
}
