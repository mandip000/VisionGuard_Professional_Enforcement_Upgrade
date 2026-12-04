import os
import smtplib
from email.message import EmailMessage

def send_email(to_email: str, subject: str, body: str):
    """Send an email using SMTP environment settings; returns (ok, message)."""
    host = os.getenv("VG_SMTP_HOST")
    user = os.getenv("VG_SMTP_USER")
    password = os.getenv("VG_SMTP_PASSWORD")
    sender = os.getenv("VG_SMTP_FROM", user or "")
    if not all((host, user, password, sender)):
        return False, "Email is not configured. Set VG_SMTP_HOST, VG_SMTP_USER, VG_SMTP_PASSWORD and VG_SMTP_FROM."
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, to_email
    msg.set_content(body)
    try:
        with smtplib.SMTP_SSL(host, int(os.getenv("VG_SMTP_PORT", "465")), timeout=15) as smtp:
            smtp.login(user, password)
            smtp.send_message(msg)
        return True, "Notification sent."
    except Exception as exc:
        return False, f"Email send failed: {exc}"
