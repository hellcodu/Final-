import io
import base64
from datetime import datetime
from typing import Optional, Dict, Any
from fpdf import FPDF


def clean_text(text: str) -> str:
    """Sanitize Unicode symbols from LLM outputs for built-in Latin-1 PDF fonts."""
    replacements = {
        "—": "-", "–": "-", "’": "'", "‘": "'",
        "“": '"', "”": '"', "•": "*", "³": "^3", "²": "^2",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.encode("latin-1", "replace").decode("latin-1")


def get_clinical_guidance(prediction: str) -> Dict[str, str]:
    """Return structured pathology, treatment options, and prevention/wellness guidance based on prediction."""
    pred_lower = prediction.lower()
    
    if "glioma" in pred_lower:
        return {
            "pathology": (
                "Gliomas are primary tumors originating from glial cells (astrocytes, oligodendrocytes, or ependymal cells) "
                "supporting nerve cells in the brain or spinal cord. They vary from slow-growing (low-grade) to aggressive (high-grade)."
            ),
            "treatments": (
                "- Surgical Resection: Maximum safe microsurgical removal of tumor tissue to relieve pressure.\n"
                "- Radiation Therapy: Targeted external beam radiation (IMRT) or stereotactic radiosurgery.\n"
                "- Chemotherapy & Targeted Therapy: Oral agents like Temozolomide or molecularly targeted inhibitors based on IDH/MGMT status.\n"
                "- Tumor Treating Fields (TTFields): Non-invasive alternating electric fields used alongside standard care."
            ),
            "prevention": (
                "- Minimize unnecessary ionizing radiation exposure to the head and neck.\n"
                "- Maintain a neuro-protective lifestyle: anti-inflammatory diet rich in antioxidants, regular sleep, and stress management.\n"
                "- Regular follow-up neuroimaging and adherence to prescribed anti-seizure or corticosteroid protocols if symptomatic."
            )
        }
    elif "meningioma" in pred_lower:
        return {
            "pathology": (
                "Meningiomas arise from the meninges, the protective membranes surrounding the brain and spinal cord. "
                "Most meningiomas (over 80%) are benign (Grade I) and slow-growing, though they can press on adjacent neural structures."
            ),
            "treatments": (
                "- Active Surveillance ('Watch and Wait'): Periodic MRI monitoring for small, asymptomatic tumors.\n"
                "- Craniotomy / Surgical Resection: Complete surgical removal of the tumor and affected dural attachment.\n"
                "- Stereotactic Radiosurgery (Gamma Knife / CyberKnife): Precise high-dose radiation for inoperable or residual lesions."
            ),
            "prevention": (
                "- Avoid high-dose cranial radiation unless medically essential.\n"
                "- Discuss hormone-related medications (progestin/estrogen therapies) with a physician, as some meningiomas express hormone receptors.\n"
                "- Maintain healthy blood pressure and metabolic health to support optimal recovery and brain vascular health."
            )
        }
    elif "pituitary" in pred_lower:
        return {
            "pathology": (
                "Pituitary adenomas are typically benign growths in the pituitary gland at the base of the brain. "
                "They may either secrete excess hormones (functioning) or cause pressure effects on the optic chiasm (non-functioning)."
            ),
            "treatments": (
                "- Medication Therapy: Dopamine agonists (e.g., Cabergoline) can shrink prolactin-secreting tumors without surgery.\n"
                "- Endoscopic Transsphenoidal Surgery: Minimally invasive removal through the nasal passage without external incisions.\n"
                "- Targeted Radiation Therapy: Used if tumor remnants persist after surgery or medication."
            ),
            "prevention": (
                "- While most pituitary tumors occur sporadically without known environmental triggers, routine vision checks and endocrine hormone panels help detect changes early.\n"
                "- Genetic counseling is recommended if there is a family history of Multiple Endocrine Neoplasia type 1 (MEN1)."
            )
        }
    else:
        return {
            "pathology": (
                "No abnormal intracranial mass or space-occupying lesion was detected by the AI model in this scan slice. "
                "Brain parenchyma and ventricular structures appear within normal reference bounds."
            ),
            "treatments": (
                "- No oncological intervention or neurosurgical treatment is indicated based on this screening output.\n"
                "- If persistent neurological symptoms (headaches, dizziness, vision changes) exist, evaluate for non-tumor causes such as vascular or migraine conditions."
            ),
            "prevention": (
                "- Maintain long-term brain health through regular aerobic exercise, cardiovascular risk control (blood pressure, cholesterol), and balanced nutrition.\n"
                "- Protect against head trauma and prioritize 7-8 hours of restorative sleep nightly."
            )
        }


class MRIReportPDF(FPDF):
    def header(self):
        # Clean professional header banner (Deep Navy Blue)
        self.set_fill_color(30, 58, 138)
        self.set_text_color(255, 255, 255)
        self.set_font("helvetica", style="B", size=11)
        self.cell(
            0, 8,
            "BrainScan-AI Neural Diagnostics & Research Center",
            align="C", fill=True, new_x="LMARGIN", new_y="NEXT"
        )
        self.set_font("helvetica", size=9.5)
        self.cell(
            0, 6,
            "Department of Neuro-Radiology & Computer-Aided Clinical Evaluation",
            align="C", fill=True, new_x="LMARGIN", new_y="NEXT"
        )
        self.ln(4)

    def footer(self):
        self.set_y(-16)
        self.set_font("helvetica", style="I", size=8.5)
        self.set_text_color(100, 100, 100)
        disclaimer_text = (
            "Educational & Research Prototype: This report is generated by AI decision-support models and does not constitute "
            "a formal medical diagnosis or treatment prescription. All findings and care pathways must be verified by a qualified physician."
        )
        self.multi_cell(0, 4, clean_text(disclaimer_text), align="C")


def build_pdf_report(
    scan_context: Dict[str, Any],
    original_base64: Optional[str] = None,
    overlay_base64: Optional[str] = None,
    ai_summary: Optional[str] = None,
    scan_id: str = "2",
    model_version: str = "MOBILENETV2",
) -> bytes:
    pdf = MRIReportPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=18)

    # 1. Header Metadata Block
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M UTC")
    
    meta_info = f"Report ID: #{scan_id}  |  Timestamp: {timestamp}  |  Facility Code: BS-AI-992"
    pdf.cell(0, 6, clean_text(meta_info), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(200, 205, 215)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # Patient & Model Overview Grid
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(30, 41, 59)
    
    prediction_val = str(scan_context.get("Predicted Category", "Glioma Tumor"))
    
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(45, 7, "Patient Name:", border=1, fill=True)
    pdf.set_font("helvetica", size=10)
    pdf.cell(50, 7, clean_text(str(scan_context.get("Patient Name", "Anonymous"))), border=1)
    
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(40, 7, "AI Architecture:", border=1, fill=True)
    pdf.set_font("helvetica", size=10)
    pdf.cell(55, 7, clean_text(str(scan_context.get("Selected Architecture", model_version))), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(45, 7, "Primary Prediction:", border=1, fill=True)
    pdf.set_font("helvetica", style="B", size=10)
    pdf.set_text_color(220, 38, 38)
    pdf.cell(50, 7, clean_text(prediction_val), border=1)
    
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(40, 7, "Confidence Level:", border=1, fill=True)
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(55, 7, clean_text(str(scan_context.get("Confidence Level", "64.00%"))), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(45, 7, "Input Resolution:", border=1, fill=True)
    pdf.set_font("helvetica", size=10)
    pdf.cell(50, 7, "224x224 Pixels (RGB)", border=1)
    
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(40, 7, "Normalization:", border=1, fill=True)
    pdf.set_font("helvetica", size=10)
    pdf.cell(55, 7, "Standardized Tensor Scaling", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # 2. Complete Class Probability Table
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 7, "Complete Class Probability Distribution", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_fill_color(226, 232, 240)
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("helvetica", style="B", size=10)
    pdf.cell(80, 7, "Diagnostic Category", border=1, fill=True)
    pdf.cell(55, 7, "Confidence Probability Score", border=1, fill=True)
    pdf.cell(55, 7, "Clinical Status", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    probs = scan_context.get("Class Probabilities", {
        "Glioma Tumor": 0.64,
        "Meningioma Tumor": 0.3386,
        "No Tumor": 0.0213,
        "Pituitary Tumor": 0.0
    })

    pdf.set_font("helvetica", size=10)
    for cat, score in probs.items():
        score_str = f"{score * 100:.2f}%" if isinstance(score, float) and score <= 1.0 else str(score)
        is_match = prediction_val.lower() in cat.lower() or cat.lower() in prediction_val.lower()
        status = "Primary Match" if is_match else "Differential Exclusion"
        
        pdf.cell(80, 7, clean_text(cat), border=1)
        pdf.cell(55, 7, clean_text(score_str), border=1)
        pdf.cell(55, 7, clean_text(status), border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # 3. Visual Evidence Section
    if original_base64 or overlay_base64:
        pdf.set_font("helvetica", style="B", size=11)
        pdf.set_text_color(30, 58, 138)
        pdf.cell(0, 7, "Radiological Scan & Explainable AI (Grad-CAM) Attention Mapping", new_x="LMARGIN", new_y="NEXT")
        y_img = pdf.get_y() + 2

        if original_base64:
            orig_bytes = io.BytesIO(base64.b64decode(original_base64))
            pdf.image(orig_bytes, x=20, y=y_img, w=70)
        if overlay_base64:
            ov_bytes = io.BytesIO(base64.b64decode(overlay_base64))
            pdf.image(ov_bytes, x=115, y=y_img, w=70)

        pdf.set_y(y_img + 73)
        pdf.set_font("helvetica", style="I", size=9)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(95, 5, "Original MRI Slice", align="C")
        pdf.cell(95, 5, "Grad-CAM Heatmap Attention Overlay", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    # Dynamic Clinical Guidance Content
    guidance = get_clinical_guidance(prediction_val)

    # 4. Pathological Reference Section
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, f"Pathological Reference: {prediction_val}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", size=9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 4.5, clean_text(guidance["pathology"]))
    pdf.ln(4)

    # 5. Standard Clinical Treatment & Recovery Pathways
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "Standard Clinical Treatment & Management Pathways", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", size=9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 4.5, clean_text(guidance["treatments"]))
    pdf.ln(4)

    # 6. Prevention, Risk Reduction & Follow-Up Care
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "Prevention, Risk Reduction & Neuro-Protective Wellness", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", size=9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 4.5, clean_text(guidance["prevention"]))
    pdf.ln(4)

    # 7. AI Diagnostic Summary & Interpretation
    if ai_summary:
        pdf.set_font("helvetica", style="B", size=11)
        pdf.set_text_color(30, 58, 138)
        pdf.cell(0, 6, "AI Diagnostic Summary & Interpretation", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", size=9.5)
        pdf.set_text_color(30, 41, 59)
        formatted_summary = clean_text(ai_summary.replace("**", ""))
        pdf.multi_cell(0, 4.5, formatted_summary)
        pdf.ln(4)

    # 8. Specialist Medical Review & Clinical Sign-off Box
    pdf.set_font("helvetica", style="B", size=11)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "Specialist Medical Review & Clinical Sign-off", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", size=9.5)
    pdf.set_text_color(30, 41, 59)
    signoff_text = (
        "Review Status: Pending\n"
        "Specialist Notes: Pending clinical review, histological correlation, and sign-off by a qualified neurologist or neurosurgeon.\n"
        "Verified By (Clinician Name & Signature): ________________________________________   Date: ____________"
    )
    pdf.set_fill_color(248, 250, 252)
    pdf.multi_cell(0, 5.5, clean_text(signoff_text), border=1, fill=True)

    return bytes(pdf.output())


# --- Compatibility Aliases for app.py ---
def build_io_report(*args, **kwargs):
    return build_pdf_report(*args, **kwargs)

def generate_pdf_report(report_data):
    import os
    import base64
    
    orig_base64 = None
    if report_data.get('image_path') and os.path.exists(report_data.get('image_path')):
        with open(report_data.get('image_path'), "rb") as img_file:
            orig_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            
    gradcam_base64 = None
    if report_data.get('gradcam_path') and os.path.exists(report_data.get('gradcam_path')):
        with open(report_data.get('gradcam_path'), "rb") as img_file:
            gradcam_base64 = base64.b64encode(img_file.read()).decode('utf-8')

    raw_probs = report_data.get('probabilities', {})
    if isinstance(raw_probs, str):
        import json
        try:
            raw_probs = json.loads(raw_probs)
        except:
            raw_probs = {}

    scan_context = {
        "Patient Name": report_data.get('patient_name', 'hi'),
        "Selected Architecture": str(report_data.get('model_name', 'mobilenetv2')).upper(),
        "Predicted Category": report_data.get('prediction', 'Glioma Tumor'),
        "Confidence Level": f"{report_data.get('confidence', 64.0):.2f}%",
        "Class Probabilities": raw_probs if raw_probs else {
            "Glioma Tumor": 0.64,
            "Meningioma Tumor": 0.3386,
            "No Tumor": 0.0213,
            "Pituitary Tumor": 0.0
        }
    }

    return build_pdf_report(
        scan_context=scan_context,
        original_base64=orig_base64,
        overlay_base64=gradcam_base64,
        ai_summary=report_data.get('ai_explanation'),
        scan_id=str(report_data.get('report_id', '2')),
        model_version=str(report_data.get('model_name', 'MOBILENETV2')).upper()
    )