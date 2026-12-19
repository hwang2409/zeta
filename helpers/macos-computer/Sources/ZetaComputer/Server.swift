import Darwin
import Foundation
import ZetaComputerCore

/// The unix socket: `~/.zeta/computer/helper.sock`, directory 0700, same-uid peers only,
/// one JSON object per line each way. `status`, `stop`, `start`, and `release_all` are served
/// at once on the connection's thread, also while an op runs; lease ops run on one serial
/// action queue. A closed connection aborts its op and closes its lease.
final class Server {
    static let maxLine = 1 << 20

    private let engine: Engine
    private let path: String
    private let actions = DispatchQueue(label: "dev.zeta.computer.actions")
    private var listener: Int32 = -1
    private var nextConnection = 1

    init(engine: Engine, path: String) {
        self.engine = engine
        self.path = path
    }

    func start() throws {
        try MacPlatform.ensureStateDirectory()
        unlink(path)
        listener = socket(AF_UNIX, SOCK_STREAM, 0)
        guard listener >= 0 else { throw HelperFailure(.internal, "socket failed: \(errno)") }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { throw HelperFailure(.internal, "socket path too long") }
        withUnsafeMutableBytes(of: &address.sun_path) { buffer in
            buffer.copyBytes(from: bytes)
            buffer[bytes.count] = 0
        }
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0, chmod(path, 0o600) == 0, listen(listener, 8) == 0 else {
            throw HelperFailure(.internal, "could not listen on \(path): \(errno)")
        }
        Thread { [self] in acceptLoop() }.start()
    }

    private func acceptLoop() {
        while true {
            let fd = accept(listener, nil, nil)
            guard fd >= 0 else { continue }
            var uid: uid_t = 0, gid: gid_t = 0
            guard getpeereid(fd, &uid, &gid) == 0, uid == getuid() else { close(fd); continue }
            var on: Int32 = 1
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
            let connection = Connection(fd: fd, id: nextConnection)
            nextConnection += 1
            Thread { [self] in serve(connection) }.start()
        }
    }

    private func serve(_ connection: Connection) {
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        reading: while true {
            let count = read(connection.fd, &chunk, chunk.count)
            if count <= 0 { break }
            buffer.append(contentsOf: chunk[0..<count])
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<newline]
                buffer = Data(buffer[(newline + 1)...])
                handle(line, connection)
            }
            if buffer.count > Server.maxLine { break reading }
        }
        engine.connectionClosed(connection.id)
        connection.close()
    }

    private func handle(_ line: Data, _ connection: Connection) {
        guard let request = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else {
            connection.write(Engine.failureReply(id: NSNull(), HelperFailure(.badRequest, "not a JSON object")))
            return
        }
        let op = request["op"] as? String ?? ""
        if Engine.isAlwaysServed(op) {
            connection.write(engine.handle(request, connection: connection.id))
        } else {
            actions.async { [engine] in connection.write(engine.handle(request, connection: connection.id)) }
        }
    }
}

final class Connection {
    let fd: Int32
    let id: Int
    private let lock = NSLock()
    private var closed = false

    init(fd: Int32, id: Int) { self.fd = fd; self.id = id }

    func write(_ reply: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: reply) else { return }
        data.append(0x0A)
        lock.lock(); defer { lock.unlock() }
        guard !closed else { return }
        data.withUnsafeBytes { bytes in
            var offset = 0
            while offset < bytes.count {
                let sent = Darwin.write(fd, bytes.baseAddress! + offset, bytes.count - offset)
                if sent <= 0 { return }
                offset += sent
            }
        }
    }

    func close() {
        lock.lock(); defer { lock.unlock() }
        guard !closed else { return }
        closed = true
        Darwin.close(fd)
    }
}
