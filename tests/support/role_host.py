"""Route a test's role binding through the production `open_root`.

The binding's permit stands in for the host permit, its watch effects for the
host's, and its switch for the role target that `zeta --role --new` or serve
`role_open` resolve. Everything after the target (claim, bind, takeover,
runtime) is the production path.
"""

from __future__ import annotations

from zeta.durable_roles import host


def bind_role(monkeypatch, binding, value=None):
    """Install `binding` for the TUI and serve open paths; return `value` (for inline use)."""
    real = host.open_root
    monkeypatch.setattr(host, "host_permit", binding.permit)

    def open_root(manager, root_id, *, target=None, effects=None, **kwargs):
        if target is None and binding.switch is not None and root_id == binding.root_id:
            target = host.RoleTarget(binding.project_id, binding.role_id, root_id, binding.switch)
        if binding.watch_effects is not None:
            effects = binding.watch_effects
        return real(manager, root_id, target=target, effects=effects, **kwargs)

    # test-contract: seam the role target and its authority, not the open path.
    monkeypatch.setattr("zeta.tui.bootstrap.open_root", open_root)
    monkeypatch.setattr("zeta.server.runtime.open_root", open_root)
    return value
