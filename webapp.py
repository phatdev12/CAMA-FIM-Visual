import os
import pickle
import re
import threading
import uuid
from collections import deque

import community as community_louvain
import networkx as nx
from flask import Flask, jsonify, render_template, request

from main import run


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NETWORKS_DIR = os.path.join(BASE_DIR, "networks")

app = Flask(__name__)
jobs = {}
jobs_lock = threading.Lock()


def _dataset_names():
    names = []
    for file_name in os.listdir(NETWORKS_DIR):
        if file_name.endswith(".pickle"):
            names.append(file_name[:-7])
    return sorted(names)


def _load_graph_for_visualization(dataset):
    path = os.path.join(NETWORKS_DIR, f"{dataset}.pickle")
    with open(path, "rb") as f:
        g = pickle.load(f)
    for u, v in g.edges():
        g[u][v]["p"] = 0.01
    return nx.convert_node_labels_to_integers(g, label_attribute="pid")


def _parse_last_seeds(output_file):
    last = []
    pattern = re.compile(r"SEEDS:\s*\[(.*)\]")
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.search(line)
            if not match:
                continue
            seed_str = match.group(1).strip()
            if not seed_str:
                last = []
                continue
            last = [int(x.strip()) for x in seed_str.split(",") if x.strip()]
    return set(last)


def _extract_summary(output_file):
    summary = {}
    wanted = {
        "Average DCV:": "average_dcv",
        "Average MF:": "average_mf",
        "Average F:": "average_f",
        "POF EA:": "pof_ea",
        "Time EA:": "time",
    }
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            for prefix, key in wanted.items():
                if line.startswith(prefix):
                    summary[key] = line[len(prefix):].strip()
    return summary


def _build_graph_payload(graph, attribute, seeds):
    # Louvain in python-louvain only supports undirected graphs.
    community_graph = graph.to_undirected(as_view=False) if graph.is_directed() else graph
    partition = community_louvain.best_partition(community_graph)
    nodes = []
    for node in graph.nodes():
        nodes.append(
            {
                "id": int(node),
                "label": str(node),
                "attribute": str(graph.nodes[node].get(attribute, "N/A")),
                "community": int(partition[node]),
                "is_seed": node in seeds,
            }
        )
    edges = [{"from": int(u), "to": int(v)} for u, v in graph.edges()]
    return {"nodes": nodes, "edges": edges}


def _append_log(job, message):
    with jobs_lock:
        job["logs"].append(message)


def _run_job(job_id, dataset, attribute, budget, runs):
    with jobs_lock:
        job = jobs[job_id]
        job["status"] = "running"

    def logger(message):
        _append_log(job, str(message))

    try:
        output_file = run([dataset], [attribute], budgets=[budget], runs=runs, log_fn=logger)
        graph = _load_graph_for_visualization(dataset)
        seeds = _parse_last_seeds(output_file)
        result = {
            "dataset": dataset,
            "attribute": attribute,
            "budget": budget,
            "runs": runs,
            "output_file": output_file,
            "summary": _extract_summary(output_file),
            "graph": _build_graph_payload(graph, attribute, seeds),
        }
        with jobs_lock:
            job["status"] = "done"
            job["result"] = result
    except Exception as exc:
        with jobs_lock:
            job["status"] = "error"
            job["error"] = str(exc)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/datasets", methods=["GET"])
def datasets():
    return jsonify({"datasets": _dataset_names()})


@app.route("/api/datasets/<dataset>/attributes", methods=["GET"])
def dataset_attributes(dataset):
    path = os.path.join(NETWORKS_DIR, f"{dataset}.pickle")
    if not os.path.exists(path):
        return jsonify({"error": "Dataset not found"}), 404

    with open(path, "rb") as f:
        graph = pickle.load(f)
    if graph.number_of_nodes() == 0:
        return jsonify({"attributes": []})
    sample_node = next(iter(graph.nodes()))
    attrs = [k for k in graph.nodes[sample_node].keys() if k != "pid"]
    return jsonify({"attributes": sorted(attrs)})


@app.route("/api/jobs", methods=["POST"])
def start_job():
    data = request.get_json(silent=True) or {}
    dataset = data.get("dataset")
    attribute = data.get("attribute")
    budget = int(data.get("budget", 40))
    runs = int(data.get("runs", 5))

    if not dataset or not attribute:
        return jsonify({"error": "dataset và attribute là bắt buộc"}), 400

    job_id = str(uuid.uuid4())
    with jobs_lock:
        jobs[job_id] = {
            "status": "queued",
            "logs": deque(maxlen=10000),
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_job, args=(job_id, dataset, attribute, budget, runs), daemon=True
    )
    thread.start()
    return jsonify({"job_id": job_id})


@app.route("/api/jobs/<job_id>", methods=["GET"])
def get_job(job_id):
    offset = int(request.args.get("offset", 0))
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        logs = list(job["logs"])
        chunk = logs[offset:]
        next_offset = offset + len(chunk)
        payload = {
            "status": job["status"],
            "logs": chunk,
            "next_offset": next_offset,
            "result": job["result"] if job["status"] == "done" else None,
            "error": job["error"],
        }
    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)
