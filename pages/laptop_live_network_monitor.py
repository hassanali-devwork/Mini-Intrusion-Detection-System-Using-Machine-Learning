"""
Experimental real-time laptop network monitor for the user's UNSW-NB15 Random Forest.

IMPORTANT:
- Captures real packets on a selected Windows adapter using Npcap + Scapy.
- Aggregates packets into directional 5-tuples and extracts the 42 columns
  expected by the uploaded ColumnTransformer.
- Many UNSW-NB15 statistical features are dataset-specific. This script uses
  approximations for unavailable flow/history features; predictions are
  exploratory, NOT a validated production IDS.
- Use only on your own device/network or networks you are authorized to monitor.
"""

import time
import threading
from collections import defaultdict, deque
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from scapy.all import sniff, IP, TCP, UDP, conf, get_if_list

MODEL_PATH = "models/random_forest_ids.joblib"
PREPROCESSOR_PATH = "models/preprocessor.joblib"

# Exact original feature order from the uploaded preprocessor.
FEATURES = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt",
    "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt",
    "synack", "ackdat", "smean", "dmean", "trans_depth",
    "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports"
]

PROTOCOL_NAMES = {1: "icmp", 6: "tcp", 17: "udp"}
FLOW_IDLE_SECONDS = 8
MAX_FLOW_AGE_SECONDS = 30
DISPLAY_LIMIT = 500


def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    return preprocessor, model


def packet_info(packet):
    """Return normalized packet metadata; skip packets without IPv4."""
    if IP not in packet:
        return None
    ip = packet[IP]
    proto_num = int(ip.proto)
    proto = PROTOCOL_NAMES.get(proto_num, str(proto_num))
    if TCP in packet:
        transport = packet[TCP]
        sport, dport = int(transport.sport), int(transport.dport)
        flags = str(transport.flags)
        window = int(transport.window)
        tcp_seq = int(transport.seq)
    elif UDP in packet:
        transport = packet[UDP]
        sport, dport = int(transport.sport), int(transport.dport)
        flags, window, tcp_seq = "", 0, 0
    else:
        sport = dport = 0
        flags, window, tcp_seq = "", 0, 0

    return {
        "time": float(packet.time),
        "src": ip.src, "dst": ip.dst,
        "sport": sport, "dport": dport,
        "proto": proto, "proto_num": proto_num,
        "length": int(len(packet)),
        "ttl": int(ip.ttl),
        "flags": flags, "window": window, "seq": tcp_seq,
        "payload_len": max(0, int(len(packet)) - int(ip.ihl) * 4),
    }


def new_flow(info):
    return {
        "start": info["time"], "last": info["time"],
        "src": info["src"], "dst": info["dst"],
        "sport": info["sport"], "dport": info["dport"],
        "proto": info["proto"], "proto_num": info["proto_num"],
        "packets": 0, "bytes": 0, "ttl_src": info["ttl"],
        "ttl_dst": info["ttl"], "src_lengths": [], "dst_lengths": [],
        "src_times": [], "dst_times": [], "tcp_flags": set(),
        "src_window": info["window"], "dst_window": info["window"],
        "src_seq": info["seq"], "dst_seq": info["seq"],
        "payload_total": 0,
    }


def make_features(flow):
    """Create all 42 columns; non-observable UNSW statistics are approximated."""
    duration = max(0.000001, flow["last"] - flow["start"])
    src_n = len(flow["src_lengths"])
    dst_n = len(flow["dst_lengths"])
    src_bytes = sum(flow["src_lengths"])
    dst_bytes = sum(flow["dst_lengths"])
    total_n = max(1, src_n + dst_n)
    total_bytes = src_bytes + dst_bytes

    def mean(values):
        return float(sum(values) / len(values)) if values else 0.0

    def intervals(times):
        if len(times) < 2:
            return []
        return [max(0.0, times[i] - times[i - 1]) for i in range(1, len(times))]

    si, di = intervals(flow["src_times"]), intervals(flow["dst_times"])
    src_ipg, dst_ipg = mean(si), mean(di)

    # UNSW's "service" cannot be inferred exactly from packet capture;
    # map common destination ports to a rough service label.
    port_service = {
        20: "ftp-data", 21: "ftp", 22: "ssh", 25: "smtp", 53: "dns",
        80: "http", 110: "pop3", 123: "ntp", 143: "imap", 443: "https",
        445: "smb", 993: "imaps", 995: "pop3s",
    }
    service = port_service.get(flow["dport"], "-")

    # Approximate state from observed TCP flags.
    flags = flow["tcp_flags"]
    if flow["proto"] == "tcp":
        state = "FIN" if "F" in flags else ("CON" if "A" in flags else
                 ("INT" if "S" in flags else "REQ"))
    elif flow["proto"] == "udp":
        state = "CON"
    else:
        state = "INT"

    # The CT* UNSW features require dataset-specific connection history.
    # Use conservative local flow counts / indicator approximations.
    f = {
        "dur": duration, "proto": flow["proto"], "service": service, "state": state,
        "spkts": src_n, "dpkts": dst_n, "sbytes": src_bytes, "dbytes": dst_bytes,
        "rate": total_n / duration, "sttl": flow["ttl_src"], "dttl": flow["ttl_dst"],
        "sload": src_bytes * 8 / duration, "dload": dst_bytes * 8 / duration,
        "sloss": 0, "dloss": 0, "sinpkt": src_ipg, "dinpkt": dst_ipg,
        "sjit": 0.0, "djit": 0.0, "swin": flow["src_window"],
        "stcpb": flow["src_seq"], "dtcpb": flow["dst_seq"],
        "dwin": flow["dst_window"], "tcprtt": 0.0, "synack": 0.0,
        "ackdat": 0.0, "smean": mean(flow["src_lengths"]),
        "dmean": mean(flow["dst_lengths"]), "trans_depth": 0,
        "response_body_len": flow["payload_total"],
        "ct_srv_src": 1, "ct_state_ttl": 1, "ct_dst_ltm": 1,
        "ct_src_dport_ltm": 1, "ct_dst_sport_ltm": 1, "ct_dst_src_ltm": 1,
        "is_ftp_login": int(flow["dport"] == 21), "ct_ftp_cmd": 0,
        "ct_flw_http_mthd": int(flow["dport"] in (80, 443)),
        "ct_src_ltm": 1, "ct_srv_dst": 1,
        "is_sm_ips_ports": int(flow["src"] == flow["dst"] and flow["sport"] == flow["dport"]),
    }
    return {name: f.get(name, 0) for name in FEATURES}


class CaptureEngine:
    def __init__(self, interface, threshold, preprocessor, model):
        self.interface = interface
        self.threshold = float(threshold)
        self.preprocessor = preprocessor
        self.model = model
        self.lock = threading.Lock()
        self.flows = {}
        self.rows = deque(maxlen=DISPLAY_LIMIT)
        self.alerts = deque(maxlen=200)
        self.packet_count = 0
        self.running = False
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None

    def _key(self, info):
        return (info["src"], info["dst"], info["sport"], info["dport"], info["proto"])

    def _finish_flow(self, key, flow):
        raw = pd.DataFrame([make_features(flow)], columns=FEATURES)
        try:
            transformed = self.preprocessor.transform(raw)
            prediction = int(self.model.predict(transformed)[0])
            probability = None
            if hasattr(self.model, "predict_proba"):
                probability = float(self.model.predict_proba(transformed)[0][1])
        except Exception as exc:
            self.error = f"Model inference failed: {exc}"
            return

        row = {
            "time": datetime.fromtimestamp(flow["last"]).strftime("%H:%M:%S"),
            "src": flow["src"], "dst": flow["dst"],
            "sport": flow["sport"], "dport": flow["dport"],
            "protocol": flow["proto"].upper(),
            "packets": flow["packets"], "bytes": flow["bytes"],
            "prediction": "Attack" if prediction == 1 else "Benign",
            "attack_probability": probability,
        }
        with self.lock:
            self.rows.appendleft(row)
            if prediction == 1 or (probability is not None and probability >= self.threshold):
                self.alerts.appendleft(row)

    def _handle_packet(self, packet):
        info = packet_info(packet)
        if info is None:
            return
        key = self._key(info)
        with self.lock:
            self.packet_count += 1
            flow = self.flows.get(key)
            if flow is None:
                flow = new_flow(info)
                self.flows[key] = flow
            direction_src = info["src"] == flow["src"]
            flow["last"] = info["time"]
            flow["packets"] += 1
            flow["bytes"] += info["length"]
            flow["payload_total"] += info["payload_len"]
            if direction_src:
                flow["src_lengths"].append(info["length"])
                flow["src_times"].append(info["time"])
                flow["ttl_src"] = info["ttl"]
                flow["src_window"] = info["window"]
                flow["src_seq"] = info["seq"]
            else:
                flow["dst_lengths"].append(info["length"])
                flow["dst_times"].append(info["time"])
                flow["ttl_dst"] = info["ttl"]
                flow["dst_window"] = info["window"]
                flow["dst_seq"] = info["seq"]
            if info["flags"]:
                flow["tcp_flags"].update(info["flags"])

    def _flush_expired(self):
        now = time.time()
        expired = []
        with self.lock:
            for key, flow in list(self.flows.items()):
                if now - flow["last"] >= FLOW_IDLE_SECONDS or now - flow["start"] >= MAX_FLOW_AGE_SECONDS:
                    expired.append((key, self.flows.pop(key)))
        for key, flow in expired:
            self._finish_flow(key, flow)

    def _capture_loop(self):
        try:
            while not self.stop_event.is_set():
                sniff(iface=self.interface, prn=self._handle_packet, store=False,
                      timeout=1, filter="ip")
                self._flush_expired()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.running = False

    def start(self):
        if self.running:
            return
        self.stop_event.clear()
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.running = False


@st.cache_resource
def get_artifacts():
    return load_artifacts()


def main():
    st.set_page_config(page_title="Laptop Live Network IDS", page_icon="🛡️",
                      layout="wide")
    st.title("🛡️ Laptop Live Network Monitor")
    st.caption("Real packet capture • Your uploaded Random Forest + preprocessor")

    st.warning(
        "Experimental live predictions: this capture pipeline approximates several "
        "UNSW-NB15 statistical features. Do not treat alerts as validated security findings."
    )

    try:
        preprocessor, model = get_artifacts()
    except Exception as exc:
        st.error(f"Could not load model files: {exc}")
        st.info("Place both joblib files in the models/ folder, or update the paths at the top.")
        st.stop()

    # Capture settings in main page (center)
    st.markdown("### Capture Settings")
    st.markdown("**Permission:** run the terminal as Administrator. Install Npcap.")
    
    interfaces = get_if_list()
    interface = st.selectbox("Network adapter", interfaces)
    st.caption("Choose your Wi-Fi/Ethernet or virtual adapter (VPN/VM) if listed.")
    
    threshold = st.slider("Alert probability threshold", 0.50, 0.99, 0.75, 0.01)
    
    col1, col2 = st.columns(2)
    with col1:
        start = st.button("▶ Start capture", type="primary")
    with col2:
        stop = st.button("■ Stop capture")

    if "capture_engine" not in st.session_state:
        st.session_state.capture_engine = None
    engine = st.session_state.capture_engine

    if start:
        if engine:
            engine.stop()
        engine = CaptureEngine(interface, threshold, preprocessor, model)
        st.session_state.capture_engine = engine
        engine.start()
    if stop and engine:
        engine.stop()

    if engine:
        with engine.lock:
            packet_count = engine.packet_count
            active_flows = len(engine.flows)
            traffic = pd.DataFrame(list(engine.rows))
            alerts = pd.DataFrame(list(engine.alerts))
        a, b, c = st.columns(3)
        a.metric("Packets captured", packet_count)
        b.metric("Active flows", active_flows)
        c.metric("Completed flows", len(traffic))
        if engine.error:
            st.error(engine.error)
        st.subheader("Recent flow predictions")
        if traffic.empty:
            st.info("Waiting for flows to become idle/complete. Generate normal traffic or wait a few seconds.")
        else:
            st.dataframe(traffic, width="stretch", hide_index=True)
        st.subheader("Alerts")
        if alerts.empty:
            st.success("No model alerts yet.")
        else:
            st.dataframe(alerts, width="stretch", hide_index=True)
    else:
        st.info("Select an adapter and press Start capture.")

    st.caption("Capture is limited to packets visible to the selected adapter and your permissions.")


if __name__ == "__main__":
    main()
