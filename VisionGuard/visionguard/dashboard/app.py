import io
from pathlib import Path
from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from visionguard.core.config import MODEL_NAME, CONFIDENCE, IOU, DB_PATH, ensure_dirs
from visionguard.core.detector import ObjectDetector, load_image_rgb
from visionguard.core.video import analyze_video
from visionguard.analytics.traffic import summarize, density_label, heatmap
from visionguard.database.repository import Repository
from visionguard.enforcement.service import EnforcementRepository
from visionguard.enforcement.speed import SpeedEstimator
from visionguard.enforcement.plates import read_plates
from visionguard.enforcement.notifications import send_email

@st.cache_resource
def detector_for(model):
    return ObjectDetector(model)

def pdf_report(row):
    buff = io.BytesIO()
    pdf = canvas.Canvas(buff, pagesize=A4)
    pdf.setTitle("VisionGuard Analysis Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(45, 800, "VisionGuard Analysis Report")
    pdf.setFont("Helvetica", 10)
    y = 765
    for key, value in row.items():
        if key == "class_counts":
            continue
        pdf.drawString(45, y, f"{key.replace('_',' ').title()}: {value}"[:110])
        y -= 18
    pdf.save()
    return buff.getvalue()

def run():
    st.set_page_config(page_title="VisionGuard", page_icon="🛰️", layout="wide")
    ensure_dirs()
    repo = Repository(DB_PATH)
    enforcement = EnforcementRepository(DB_PATH)
    st.sidebar.title("🛰️ VisionGuard")
    st.sidebar.caption("AI Computer Vision Intelligence")
    page = st.sidebar.radio("Workspace", ["Overview", "Image Detection",
        "Video & Tracking", "Live Monitoring", "Vehicle Registry & Fines",
        "Traffic Office", "History & Reports", "About"])
    model = st.sidebar.text_input("YOLO model", MODEL_NAME)
    conf = st.sidebar.slider("Confidence", 0.05, 0.95, CONFIDENCE, 0.05)
    iou = st.sidebar.slider("IoU threshold", 0.10, 0.90, IOU, 0.05)

    if page == "Overview":
        st.title("VisionGuard Intelligence")
        st.caption("Detect • Track • Analyze • Report")
        rows = repo.list()
        if rows:
            df = pd.DataFrame(rows)
            a,b,c,d = st.columns(4)
            a.metric("Sessions", len(df))
            b.metric("Objects", int(df.total_objects.sum()))
            c.metric("Vehicles", int(df.vehicle_count.sum()))
            d.metric("People", int(df.person_count.sum()))
            chart = df.sort_values("created_at").tail(25)
            st.plotly_chart(px.line(chart, x="created_at",
                y=["total_objects","vehicle_count","person_count"],
                markers=True, title="Recent analysis activity"), use_container_width=True)
            st.plotly_chart(px.histogram(df, x="density", color="density",
                title="Heuristic density distribution"), use_container_width=True)
        else:
            st.info("No saved analyses yet. Start with Image Detection.")
        st.subheader("Platform modules")
        st.write("YOLO detection · ByteTrack tracking · experimental live camera · plate OCR proposals · calibrated speed estimates · pending-review fine workflow · owner notifications · payment-office directory · SQLite history · CSV/PDF reports · REST API")

    elif page == "Image Detection":
        st.title("Image Detection")
        upload = st.file_uploader("Upload JPG, PNG or WebP", type=["jpg","jpeg","png","webp"])
        if upload:
            try:
                rgb = load_image_rgb(upload.getvalue())
                with st.spinner("Running YOLO inference..."):
                    annotated, detections = detector_for(model).detect(rgb, conf, iou)
                result = summarize(detections)
                density = density_label(result["total_objects"])
                left, right = st.columns([1.6,1])
                with left:
                    st.image(annotated, caption="Annotated output", use_container_width=True)
                    output = io.BytesIO()
                    Image.fromarray(annotated).save(output, format="PNG")
                    st.download_button("Download annotated image", output.getvalue(),
                                       "visionguard_result.png", "image/png")
                with right:
                    st.metric("Objects", result["total_objects"])
                    st.metric("Vehicles", result["vehicle_count"])
                    st.metric("People", result["person_count"])
                    st.metric("Density heuristic", density)
                    if result["class_counts"]:
                        st.dataframe(pd.DataFrame([{"Class":k,"Count":v}
                            for k,v in result["class_counts"].items()]), hide_index=True)
                st.subheader("Detection heatmap")
                st.image(heatmap(detections, rgb.shape[1], rgb.shape[0]),
                         clamp=True, caption="Detection-center frequency grid")
                if st.button("Save to analysis history", type="primary"):
                    repo.save(upload.name, "image", model, result, density)
                    st.success("Saved successfully.")
            except Exception as exc:
                st.error(f"Image processing failed: {exc}")

    elif page == "Video & Tracking":
        st.title("Video Analysis & Object Tracking")
        upload = st.file_uploader("Upload MP4, MOV, AVI or MKV",
                                  type=["mp4","mov","avi","mkv"])
        max_frames = st.slider("Maximum frames", 100, 1200, 600, 100)
        if upload and st.button("Analyze video", type="primary"):
            path = Path("data/uploads") / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(upload.name).name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(upload.getvalue())
            progress = st.progress(0.0)
            try:
                with st.spinner("Tracking objects across frames..."):
                    output, summary = analyze_video(path, detector_for(model), conf, iou,
                        max_frames, lambda x: progress.progress(x))
                st.success("Video analysis completed.")
                st.video(str(output))
                cols = st.columns(4)
                cols[0].metric("Frames", summary["processed_frames"])
                cols[1].metric("Peak objects/frame", summary["peak_objects"])
                cols[2].metric("Peak vehicles/frame", summary["vehicle_count_peak"])
                cols[3].metric("Average objects/frame", summary["average_objects_per_frame"])
                st.json(summary)
                st.download_button("Download annotated video", output.read_bytes(),
                                   output.name, "video/mp4")
                if st.button("Save video summary"):
                    compact = {"total_objects":summary["peak_objects"],
                        "vehicle_count":summary["vehicle_count_peak"],
                        "person_count":summary["person_count_peak"],
                        "class_counts":summary["class_counts_peak"]}
                    repo.save(upload.name, "video", model, compact, summary["density"])
                    st.success("Video summary saved.")
            except Exception as exc:
                st.error(f"Video processing failed: {exc}")
            finally:
                progress.empty()

    elif page == "Live Monitoring":
        st.title("Live Traffic Camera Monitoring")
        st.warning("Experimental portfolio mode: speed is estimated from image motion and a manually calibrated scene. It is not certified evidence. Verify every event before issuing a real penalty.")
        c1, c2, c3 = st.columns(3)
        speed_limit = c1.number_input("Speed limit (km/h)", min_value=5.0, max_value=200.0, value=50.0, step=5.0)
        pixels_per_meter = c2.number_input("Pixels per metre calibration", min_value=1.0, max_value=5000.0, value=50.0, step=1.0)
        fine_amount = c3.number_input("Demo fine amount (NPR)", min_value=0, max_value=100000, value=1500, step=100)
        st.caption("Calibration: measure a known distance on the road image and divide its pixel length by its real-world length in metres. Perspective changes make one global scale inaccurate; use a calibrated road-plane homography for real deployment.")
        st.markdown("**Camera:** allow browser camera access when prompted. For a CCTV/RTSP stream, connect an authorized camera through a secure backend rather than exposing credentials in the browser.")
        shared = st.session_state.setdefault("vg_live_shared", {"latest": [], "events": [], "frame": 0})
        try:
            from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
            import av
            import threading
            class TrafficProcessor(VideoProcessorBase):
                def __init__(self):
                    self.lock = threading.Lock()
                    self.estimator = SpeedEstimator(pixels_per_meter)
                    self.counter = 0
                def recv(self, frame):
                    image = frame.to_ndarray(format="bgr24")
                    annotated, detections = detector_for(model).track(image, conf, iou)
                    self.counter += 1
                    latest, events, active = [], [], []
                    for d in detections:
                        if d.track_id is None or d.label.lower() not in {"car", "motorcycle", "bus", "truck"}:
                            continue
                        active.append(d.track_id)
                        center = ((d.x1+d.x2)/2, (d.y1+d.y2)/2)
                        reading = self.estimator.update(d.track_id, center)
                        if reading:
                            latest.append({"track_id":d.track_id,"vehicle":d.label,"speed_kmh":round(reading.speed_kmh,1)})
                            if reading.speed_kmh > speed_limit:
                                events.append({"track_id":d.track_id,"vehicle":d.label,"speed_kmh":round(reading.speed_kmh,1),"limit":speed_limit,"fine":fine_amount})
                    self.estimator.retain(active)
                    plate_data = []
                    if self.counter % 15 == 0:
                        plate_data, _ = read_plates(image)
                        for plate in plate_data:
                            x,y,w,h = plate["bbox"]
                            import cv2
                            cv2.rectangle(annotated,(x,y),(x+w,y+h),(255,180,0),2)
                            if plate.get("text"):
                                cv2.putText(annotated,plate["text"],(x,max(20,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,180,0),2)
                    with self.lock:
                        shared["latest"] = latest
                        shared["events"] = events
                        shared["frame"] = self.counter
                        shared["plates"] = [{"text":p.get("text", ""),"bbox":p["bbox"]} for p in plate_data]
                    return av.VideoFrame.from_ndarray(annotated, format="bgr24")
            webrtc_streamer(key="visionguard-live", video_processor_factory=TrafficProcessor,
                rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                media_stream_constraints={"video": True, "audio": False}, async_processing=True)
            @st.fragment(run_every="2s")
            def live_metrics():
                st.metric("Frames processed", shared.get("frame", 0))
                readings = shared.get("latest", [])
                if readings:
                    st.dataframe(pd.DataFrame(readings), use_container_width=True, hide_index=True)
                else:
                    st.info("Start the camera and wait for tracked vehicles to move through the frame.")
                st.subheader("Latest plate OCR proposals")
                plates = shared.get("plates", [])
                if plates:
                    st.dataframe(pd.DataFrame(plates), use_container_width=True, hide_index=True)
                    st.caption("OCR is experimental; manually confirm the plate characters in the Fines page.")
                else:
                    st.caption("No plate proposal yet. Plate detection runs periodically and depends on resolution, angle and lighting.")
                events = shared.get("events", [])
                if events:
                    st.warning(f"{len(events)} possible overspeed event(s) in the latest frame")
                    st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
            live_metrics()
            current_events = shared.get("events", [])
            if current_events:
                st.subheader("Prepare a pending overspeed fine")
                st.caption("Match the tracked vehicle to a manually confirmed number plate. This only creates a review draft; it does not issue a legal fine.")
                with st.form("live_event_fine_form"):
                    event_choice = st.selectbox("Detected vehicle track", list(range(len(current_events))),
                        format_func=lambda i: f"Track {current_events[i]['track_id']} · {current_events[i]['speed_kmh']} km/h")
                    confirmed_plate = st.text_input("Manually confirm number plate")
                    draft = st.form_submit_button("Create pending-review fine")
                    if draft:
                        event = current_events[event_choice]
                        if confirmed_plate.strip():
                            fine_id = enforcement.create_violation(confirmed_plate, "Overspeeding",
                                event["speed_kmh"], event["limit"], event["fine"])
                            st.success(f"Pending-review fine draft #{fine_id} created for track {event['track_id']}.")
                        else:
                            st.error("Confirm the number plate before creating the fine draft.")
        except ImportError:
            st.error("Live camera dependency is missing. Run: python -m pip install streamlit-webrtc av")
        st.caption("Live speed readings are estimates only. A production system needs calibrated radar/LIDAR or certified video analytics, synchronized timestamps, audit logs and authority approval.")

    elif page == "Vehicle Registry & Fines":
        st.title("Vehicle Owner Registry & Violation Desk")
        st.caption("Use synthetic/demo owner records only unless you have lawful authority to process real vehicle-owner data.")
        with st.expander("Register or update a demo vehicle owner", expanded=True):
            with st.form("owner_form"):
                plate = st.text_input("Vehicle number plate", placeholder="e.g. BA 2 PA 1234")
                owner_name = st.text_input("Owner name")
                phone = st.text_input("Phone number")
                email = st.text_input("Email address")
                vehicle_type = st.selectbox("Vehicle type", ["Car", "Motorcycle", "Bus", "Truck", "Other"])
                submitted = st.form_submit_button("Save vehicle record")
                if submitted:
                    if plate.strip() and owner_name.strip():
                        enforcement.save_owner(plate, owner_name, phone, email, vehicle_type)
                        st.success("Demo owner record saved.")
                    else:
                        st.error("Plate and owner name are required.")
        owners = enforcement.owners()
        if owners:
            st.subheader("Registered vehicles")
            st.dataframe(pd.DataFrame(owners), use_container_width=True, hide_index=True)
        st.divider()
        st.subheader("Create a violation record")
        with st.form("violation_form"):
            v_plate = st.text_input("Confirmed plate number")
            v_type = st.selectbox("Violation", ["Overspeeding", "Red-light violation (manual evidence)", "Wrong-way driving (manual evidence)", "Illegal parking (manual evidence)", "Helmet/seatbelt violation (manual evidence)", "Other"])
            measured = st.number_input("Measured speed / value (optional)", min_value=0.0, value=0.0)
            limit = st.number_input("Applicable speed limit (km/h)", min_value=0.0, value=float(speed_limit if 'speed_limit' in locals() else 50.0))
            amount = st.number_input("Proposed fine (NPR)", min_value=0, value=1500, step=100)
            create = st.form_submit_button("Create pending-review record")
            if create:
                if v_plate.strip():
                    vid = enforcement.create_violation(v_plate, v_type, measured if measured else None, limit if v_type == "Overspeeding" else None, amount)
                    st.success(f"Violation #{vid} created as PENDING REVIEW. No official fine has been issued.")
                else:
                    st.error("Enter a confirmed plate number.")
        st.divider()
        st.subheader("Review queue")
        violations = enforcement.violations()
        if violations:
            st.dataframe(pd.DataFrame(violations), use_container_width=True, hide_index=True)
            pending = [v for v in violations if v["status"] == "PENDING_REVIEW"]
            if pending:
                selected = st.selectbox("Select pending record", [v["id"] for v in pending])
                a,b = st.columns(2)
                if a.button("Approve record", type="primary"):
                    enforcement.set_status(selected, "APPROVED")
                    st.success("Record approved in this demo. Configure notifications to contact the registered owner.")
                    st.rerun()
                if b.button("Reject record"):
                    enforcement.set_status(selected, "REJECTED")
                    st.rerun()
            approved = [v for v in violations if v["status"] == "APPROVED" and v["contact"]]
            if approved:
                chosen = st.selectbox("Approved record to notify", [v["id"] for v in approved], key="notify_id")
                if st.button("Send owner email notification"):
                    item = next(v for v in approved if v["id"] == chosen)
                    owner = enforcement.owner(item["plate"]) or {}
                    if not owner.get("email"):
                        st.error("No email is registered for this vehicle.")
                    else:
                        office = enforcement.office()
                        ok, message = send_email(owner["email"], f"VisionGuard demo notice: {item['violation_type']}",
                            f"A traffic event record for vehicle {item['plate']} has been approved in the VisionGuard demonstration system.\nProposed fine: NPR {item['fine_amount']}\nStatus: APPROVED - verify with the official authority before payment.\nPayment office: {office['office_name']}\nAddress: {office['address']}\nInstructions: {office['payment_instructions']}")
                        (st.success if ok else st.warning)(message)
        else:
            st.info("No violation records yet.")

    elif page == "Traffic Office":
        st.title("Traffic Office & Fine Payment Information")
        st.warning("Enter and verify the current official payment-office details with the relevant traffic authority. The starter values are placeholders, not verified directions.")
        office = enforcement.office()
        with st.form("office_form"):
            office_name = st.text_input("Traffic office name", office["office_name"])
            office_address = st.text_area("Full address", office["address"])
            office_map = st.text_input("Map link", office["map_url"])
            instructions = st.text_area("Payment instructions", office["payment_instructions"])
            if st.form_submit_button("Save office details"):
                enforcement.save_office(office_name, office_address, office_map, instructions)
                st.success("Office information updated.")
                st.rerun()
        st.subheader("Current payment office")
        st.write(f"**{office['office_name']}**")
        st.write(office["address"])
        st.write(office["payment_instructions"])
        if office["map_url"] and office["map_url"] != "https://maps.google.com":
            st.link_button("Open payment office map", office["map_url"])
        st.info("A production release should use official office records, verified map coordinates, approved payment gateways and receipts. Do not direct citizens to an unverified address or personal payment account.")

    elif page == "History & Reports":
        st.title("History & Reports")
        rows = repo.list(500)
        if not rows:
            st.info("No saved analysis records.")
        else:
            df = pd.DataFrame(rows)
            st.dataframe(df.drop(columns=["class_counts"]), use_container_width=True, hide_index=True)
            st.download_button("Export CSV", df.drop(columns=["class_counts"]).to_csv(index=False),
                               "visionguard_history.csv", "text/csv")
            st.download_button("Download latest PDF report", pdf_report(rows[0]),
                               "visionguard_report.pdf", "application/pdf")
            with st.expander("Delete a history record"):
                chosen = st.selectbox("Session ID", [int(r["id"]) for r in rows])
                if st.button("Delete selected record"):
                    repo.delete(chosen)
                    st.rerun()

    else:
        st.title("About VisionGuard")
        st.markdown("""
        VisionGuard is an educational and portfolio computer-vision system for
        traffic-scene analysis. It combines YOLO object detection, ByteTrack
        multi-object tracking, OpenCV video processing, Streamlit, FastAPI and SQLite.

        **Limitations:** Density is a simple count-based heuristic. Plate OCR and image-motion speed estimates are experimental and must not be treated as legal evidence. Red-light, wrong-way, parking, helmet and seatbelt records are manual-evidence workflows, not automatic validated detectors. Official fines require authorized human review. Only process footage and owner information when legally authorized.
        """)
