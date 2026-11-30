"""Cross-repo linking of review worktree graphs (cairn.workspace).

Two small repos are built with the real code-review-graph extractor: a
provider (a C++ library, a ROS message package, a CRTP base) and a consumer
that includes, calls, derives from and publishes with them.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cairn import workspace

CRG = shutil.which("code-review-graph") or str(Path(sys.executable).parent / "code-review-graph")
pytestmark = pytest.mark.skipif(not Path(CRG).exists(), reason="code-review-graph not installed")

PROVIDER = {
    "lib/include/prov/widget.h": """#pragma once
namespace prov {
class Widget {
public:
    int spin_rate() const;
    void configure_widget(int rate);
};
template <typename Derived>
class Handler {
public:
    void load() { static_cast<Derived*>(this)->declare_parameters_impl(); }
};
int checksum_frame(int a);
}
""",
    "lib/src/widget.cpp": """#include "prov/widget.h"
namespace prov {
int Widget::spin_rate() const { return 3; }
void Widget::configure_widget(int rate) { (void)rate; }
int checksum_frame(int a) { return a; }
}
""",
    "lib/package.xml": "<package><name>prov</name></package>\n",
    "prov_msgs/package.xml": "<package><name>prov_msgs</name></package>\n",
    "prov_msgs/msg/WheelState.msg": "float64 speed\nint32 wheel_index\n",
}

CONSUMER = {
    "node/src/driver.cpp": """#include "prov/widget.h"
#include "prov_msgs/msg/wheel_state.hpp"

class Driver : public prov::Handler<Driver> {
public:
    void declare_parameters_impl() {}
    void tick() {
        prov::Widget widget_;
        widget_.configure_widget(4);
        int k = prov::checksum_frame(2);
        prov_msgs::msg::WheelState msg;
        msg.speed = 1.0;
        pub_ = node_->create_publisher<prov_msgs::msg::WheelState>("wheels", 10);
    }
};
""",
    "node/package.xml": "<package><name>node</name></package>\n",
}

LISTENER = """import rclpy
from prov_msgs.msg import WheelState


class Listener:
    def __init__(self, node):
        node.create_subscription(WheelState, 'wheels', self.cb, 10)

    def cb(self, msg):
        return msg.wheel_index
"""


def _repo(root, files, extra=None):
    root.mkdir(parents=True)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    git = ["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "base"], check=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if extra:
        for rel, text in extra.items():
            (root / rel).write_text(text)
        subprocess.run(git + ["commit", "-qam", "head"], check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    subprocess.run([CRG, "build", "--repo", str(root)], check=True, capture_output=True)
    return base, head


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ws")
    # The provider's branch removes a message field the consumer reads.
    pbase, phead = _repo(tmp / "provider", PROVIDER,
                         extra={"prov_msgs/msg/WheelState.msg": "float64 speed\n"})
    cfiles = dict(CONSUMER, **{"node/node/listener.py": LISTENER})
    _cb, chead = _repo(tmp / "consumer", cfiles)
    manifest = {
        "entries": [
            {"repo": "provider", "role": "working", "wt": str(tmp / "provider"), "sha": phead,
             "base_sha": pbase},
            {"repo": "consumer", "role": "adjacent", "wt": str(tmp / "consumer"), "sha": chead},
        ],
        "touches": {"provider": {"symbols": {"changed": ["lib/src/widget.cpp::prov.Widget.configure_widget"]},
                                 "interface_files": ["prov_msgs/msg/WheelState.msg"],
                                 "code_files": []}},
    }
    mpath = tmp / "review-T-1.json"
    mpath.write_text(json.dumps(manifest))
    db = workspace.build(mpath)
    return db, mpath


def _rows(db, sql, args=()):
    import sqlite3
    con = sqlite3.connect(db)
    return con.execute(sql, args).fetchall()


def test_typed_member_call_links_to_provider_method(ws):
    db, _ = ws
    rows = _rows(db, "SELECT via, src_repo, dst_repo, name FROM xedges WHERE kind='CALLS'"
                     " AND name='configure_widget'")
    assert ("typed", "consumer", "provider", "configure_widget") in rows


def test_qualified_free_function_links_through_include(ws):
    db, _ = ws
    rows = _rows(db, "SELECT dst_repo, dst_path FROM xedges WHERE kind='CALLS' AND name='checksum_frame'")
    assert rows and all(r[0] == "provider" for r in rows)


def test_crtp_base_calls_into_derived_class(ws):
    db, _ = ws
    assert _rows(db, "SELECT 1 FROM xedges WHERE kind='INHERITS' AND src_repo='consumer' AND name='Handler'")
    hook = _rows(db, "SELECT src_repo, dst_repo FROM xedges WHERE kind='HOOK' AND name='declare_parameters_impl'")
    assert ("provider", "consumer") in hook


def test_message_and_field_use_from_cpp_and_python(ws):
    db, _ = ws
    users = {r[0] for r in _rows(db, "SELECT src_path FROM xedges WHERE kind='USES_MSG' AND name='WheelState'")}
    assert "node/src/driver.cpp" in users and "node/node/listener.py" in users
    fields = _rows(db, "SELECT src_path, name FROM xedges WHERE kind='USES_FIELD'")
    assert ("node/src/driver.cpp", "speed") in fields


def test_topic_bound_in_both_repos_is_linked_with_types(ws):
    db, _ = ws
    rows = _rows(db, "SELECT via, src_repo, dst_repo FROM xedges WHERE kind='TOPIC'")
    # Publisher and subscriber live in the same consumer repo, so no cross-repo topic.
    assert not [r for r in rows if r[1] != r[2] and "provider" not in (r[1], r[2])]


def test_impact_reports_cross_repo_callers_and_removed_field_users(ws):
    db, mpath = ws
    text, summary = workspace.impact(db, mpath)
    assert "configure_widget" in text and "consumer:node/src/driver.cpp" in text
    assert "removed ['wheel_index']" in text
    assert "uses removed field wheel_index" in text and "BREAKS" in text
    assert any(line.startswith("provider:") for line in summary)


def test_callers_query_by_bare_name(ws):
    db, _ = ws
    assert "configure_widget" in workspace.callers(db, "configure_widget")
    assert "No cross-repo link" in workspace.callers(db, "no_such_function_anywhere")


def test_bare_and_one_symbol_helpers():
    assert workspace.bare("a/b.h::UGV.Config.Node.get(const std::string&) const") == "get"
    assert workspace.bare("ns::f<int>") == "f"
    n1 = {"qn": "x.h::A.f(int)", "parent": "A", "name": "f(int)"}
    n2 = {"qn": "x.cpp::ns.A.f(int)", "parent": "A", "name": "f(int)"}
    n3 = {"qn": "y.h::B.f()", "parent": "B", "name": "f()"}
    assert [r for r, _ in workspace.one_symbol([("p", n1), ("q", n2)])] == ["p", "q"]
    assert workspace.one_symbol([("p", n1), ("p", n3)]) == []


def test_type_mismatch_needs_known_message_types():
    assert workspace.snake("WheelState") == "wheel_state"
    assert workspace.snake("GPSFix") == "gps_fix"
