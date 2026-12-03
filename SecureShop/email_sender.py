import os
import smtplib
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import config


def send_email_with_attachment(subject, body, recipient_email, attachment_path):
    """Send an alert email with the given file attached.

    SMTP credentials come from environment variables / `.env` (see config.py).
    Raises RuntimeError if they are not configured.
    """
    if not (config.SMTP_SENDER and config.SMTP_PASSWORD):
        raise RuntimeError(
            "Email is not configured: set SECURESHOP_SMTP_SENDER and "
            "SECURESHOP_SMTP_PASSWORD in your environment or .env file."
        )

    msg = MIMEMultipart()
    msg['From'] = config.SMTP_SENDER
    msg['To'] = recipient_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    # Attach the video file
    with open(attachment_path, "rb") as attachment:
        part = MIMEBase('application', 'octet-stream')
        part.set_payload(attachment.read())
    encoders.encode_base64(part)
    part.add_header('Content-Disposition',
                    f'attachment; filename="{os.path.basename(attachment_path)}"')
    msg.attach(part)

    with smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT) as server:
        server.starttls()
        server.login(config.SMTP_SENDER, config.SMTP_PASSWORD)
        server.send_message(msg)
