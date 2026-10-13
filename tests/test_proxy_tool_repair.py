"""Response-side tool-call repair in CairnResponseFilter."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from cairn.proxy.response_filter import CairnResponseFilter


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


def tool_stream(name, input_chunks, index=1):
    out = sse("message_start", {"type": "message_start", "message": {"usage": {}}})
    out += sse("content_block_start", {"type": "content_block_start", "index": index,
               "content_block": {"type": "tool_use", "id": "toolu_1", "name": name, "input": {}}})
    for ch in input_chunks:
        out += sse("content_block_delta", {"type": "content_block_delta", "index": index,
                   "delta": {"type": "input_json_delta", "partial_json": ch}})
    out += sse("content_block_stop", {"type": "content_block_stop", "index": index})
    out += sse("message_stop", {"type": "message_stop"})
    return out


def run(stream, tool_names=("Bash", "TaskStop", "Read"), chunk=7):
    f = CairnResponseFilter(tool_names)
    out = b"".join(f.process_chunk(stream[i:i + chunk]) for i in range(0, len(stream), chunk))
    out += f.flush()
    return out, f


def events(out):
    evts = []
    for block in out.split(b"\n\n"):
        for line in block.split(b"\n"):
            if line.startswith(b"data: "):
                evts.append(json.loads(line[6:]))
    return evts


def tool_call(out):
    evts = events(out)
    name = next(e["content_block"]["name"] for e in evts if e["type"] == "content_block_start")
    raw = "".join(e["delta"]["partial_json"] for e in evts
                  if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
    order = [e["type"] for e in evts]
    return name, raw, order


def test_untouched_call_is_forwarded_byte_for_byte():
    raw = '{"command": "ls -la", "description": "List"}'
    out, f = run(tool_stream("Bash", [raw[:10], raw[10:30], raw[30:]]))
    name, got, order = tool_call(out)
    assert (name, got) == ("Bash", raw)
    assert order.index("content_block_delta") < order.index("content_block_stop")
    assert f.repairs == []


def test_tool_name_case_is_repaired():
    out, f = run(tool_stream("bash", ['{"command": "ls"}']))
    assert tool_call(out)[0] == "Bash"
    assert f.repairs


def test_unknown_name_without_unique_match_is_left_alone():
    out, f = run(tool_stream("Nope", ['{}']))
    assert tool_call(out)[0] == "Nope"
    assert f.repairs == []


def test_leaked_markup_in_id_param_is_stripped():
    raw = json.dumps({"task_id": "bdd7z04u2</task-id> </invoke>"})
    out, f = run(tool_stream("TaskStop", [raw]))
    assert json.loads(tool_call(out)[1]) == {"task_id": "bdd7z04u2"}


def test_markup_in_real_content_is_left_alone():
    cmd = "printf '%s' '<p>x</p> </invoke>'"
    raw = json.dumps({"command": cmd})
    out, f = run(tool_stream("Bash", [raw]))
    assert tool_call(out)[1] == raw


def test_unparseable_input_passes_through():
    out, f = run(tool_stream("Bash", ['{"command": "ls"']))
    assert tool_call(out)[1] == '{"command": "ls"'


def test_input_held_without_stop_is_flushed():
    stream = tool_stream("Bash", ['{"command": "ls"}'])
    stream = stream.split(b"event: content_block_stop")[0]
    out, _ = run(stream)
    assert tool_call(out)[1] == '{"command": "ls"}'
