# -*- coding: utf-8 -*-
"""
Flask Web Application for NLP Summarization Pipeline.

Provides a web interface to upload documents, run preprocessing,
extractive/abstractive summarization, and ROUGE evaluation.
"""

import os
import sys
import json
import logging
import traceback
import tempfile
from typing import Dict, List, Optional
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.lib import colors

import config
from src.utils import set_seed
from src.preprocessor import TextPreprocessor
from src.extractive_model import ExtractiveSummarizer
from src.evaluator import Evaluator

logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload
app.config["UPLOAD_FOLDER"] = tempfile.mkdtemp()

ALLOWED_EXTENSIONS = {"docx", "pdf"}

set_seed(config.RANDOM_SEED)

preprocessor = TextPreprocessor()
extractive_summarizer = ExtractiveSummarizer()
evaluator = Evaluator()

# Lazy-load abstractive summarizer (heavy model)
_abstractive_summarizer = None


def get_abstractive_summarizer():
    """Lazy-load the abstractive summarizer to avoid slow startup."""
    global _abstractive_summarizer
    if _abstractive_summarizer is None:
        try:
            from src.abstractive_model import AbstractiveSummarizer
            _abstractive_summarizer = AbstractiveSummarizer()
            checkpoint_path = os.path.join(config.MODEL_CHECKPOINT_DIR, "best_model")
            if os.path.exists(checkpoint_path):
                _abstractive_summarizer._load_checkpoint(checkpoint_path)
            else:
                _abstractive_summarizer._load_model()
        except Exception as e:
            logger.warning("Could not load abstractive model: %s", e)
            return None
    return _abstractive_summarizer


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def sanitize_text_for_pdf(text: str) -> str:
    """Clean text for safe PDF rendering."""
    if not text:
        return ""
    # Replace problematic characters
    text = str(text)
    # Replace newlines with <br/> for reportlab
    text = text.replace('\r\n', '<br/>').replace('\n', '<br/>').replace('\r', '<br/>')
    # Escape HTML special chars except our <br/>
    text = text.replace('&', '&amp;').replace('<br/>', '|||BR|||')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    text = text.replace('|||BR|||', '<br/>')
    return text


def generate_summary_pdf(doc_name: str, extractive: str, abstractive: str, eval_data: Optional[Dict] = None) -> BytesIO:
    """
    Generate a PDF document with summarization results.
    
    Args:
        doc_name: Document name/title
        extractive: Extractive summary text
        abstractive: Abstractive summary text
        eval_data: Optional evaluation data with ROUGE scores
    
    Returns:
        BytesIO object containing the PDF
    """
    try:
        pdf_buffer = BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=A4, topMargin=0.5*inch, bottomMargin=0.5*inch)
        
        # Define styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            textColor=colors.HexColor('#1a202c'),
            spaceAfter=6,
            fontName='Helvetica-Bold'
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=12,
            textColor=colors.HexColor('#2d3748'),
            spaceAfter=6,
            fontName='Helvetica-Bold'
        )
        
        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['BodyText'],
            fontSize=10,
            leading=14,
            alignment=0,
            textColor=colors.HexColor('#2d3748')
        )
        
        # Content
        content = []
        
        # Title
        safe_doc_name = sanitize_text_for_pdf(doc_name)
        content.append(Paragraph(f"Hasil Summarization: {safe_doc_name}", title_style))
        content.append(Paragraph(f"Tanggal: {datetime.now().strftime('%d %B %Y | %H:%M:%S')}", styles['Normal']))
        content.append(Spacer(1, 0.2*inch))
        
        # Extractive Section
        content.append(Paragraph("EXTRACTIVE SUMMARIZATION", heading_style))
        if extractive and extractive.strip() and extractive != 'N/A':
            safe_extractive = sanitize_text_for_pdf(extractive)
            content.append(Paragraph(safe_extractive, body_style))
        else:
            content.append(Paragraph("Tidak ada hasil", body_style))
        content.append(Spacer(1, 0.2*inch))
        
        # Abstractive Section
        content.append(Paragraph("ABSTRACTIVE SUMMARIZATION", heading_style))
        if abstractive and abstractive.strip() and abstractive != 'N/A':
            safe_abstractive = sanitize_text_for_pdf(abstractive)
            content.append(Paragraph(safe_abstractive, body_style))
        else:
            content.append(Paragraph("Tidak ada hasil", body_style))
        content.append(Spacer(1, 0.2*inch))
        
        # Evaluation Section
        if eval_data and isinstance(eval_data, dict):
            content.append(Paragraph("ROUGE EVALUATION", heading_style))
            
            # F1-Scores Summary
            ext_scores = eval_data.get('extractive_scores', {})
            abs_scores = eval_data.get('abstractive_scores', {})
            
            if ext_scores and abs_scores:
                # Calculate averages
                ext_avg = (ext_scores.get('rouge1', {}).get('fmeasure', 0) +
                          ext_scores.get('rouge2', {}).get('fmeasure', 0) +
                          ext_scores.get('rougeL', {}).get('fmeasure', 0)) / 3
                abs_avg = (abs_scores.get('rouge1', {}).get('fmeasure', 0) +
                          abs_scores.get('rouge2', {}).get('fmeasure', 0) +
                          abs_scores.get('rougeL', {}).get('fmeasure', 0)) / 3
                
                # F1-Score table
                table_data = [
                    ['Metrik', 'Extractive F1', 'Abstractive F1'],
                    ['ROUGE-1', f"{ext_scores.get('rouge1', {}).get('fmeasure', 0):.4f}",
                               f"{abs_scores.get('rouge1', {}).get('fmeasure', 0):.4f}"],
                    ['ROUGE-2', f"{ext_scores.get('rouge2', {}).get('fmeasure', 0):.4f}",
                               f"{abs_scores.get('rouge2', {}).get('fmeasure', 0):.4f}"],
                    ['ROUGE-L', f"{ext_scores.get('rougeL', {}).get('fmeasure', 0):.4f}",
                               f"{abs_scores.get('rougeL', {}).get('fmeasure', 0):.4f}"],
                    ['Rata-rata', f"{ext_avg:.4f}", f"{abs_avg:.4f}"]
                ]
                
                table = Table(table_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d3748')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                    ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#cccccc')),
                    ('FONTSIZE', (0, 1), (-1, -1), 9),
                ]))
                
                content.append(table)
                content.append(Spacer(1, 0.1*inch))
                
                best = "Extractive" if ext_avg >= abs_avg else "Abstractive"
                content.append(Paragraph(f"Best Method: {best} (F1 avg: {max(ext_avg, abs_avg):.4f})", body_style))
        
        # Build PDF
        doc.build(content)
        pdf_buffer.seek(0)
        return pdf_buffer
    
    except Exception as e:
        logger.error("Error generating PDF: %s", traceback.format_exc())
        raise
# =============================================================================

@app.route("/")
def index():
    """Serve the main web interface."""
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_file():
    """Upload and extract text from Word or PDF document."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "File type not allowed. Use Word (.docx) or PDF."}), 400

        ext = file.filename.rsplit(".", 1)[1].lower()
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], f"upload.{ext}")
        file.save(filepath)

        # Extract text from document
        text_content = ""
        if ext == "docx":
            try:
                from docx import Document
                doc = Document(filepath)
                text_content = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            except ImportError as e:
                return jsonify({"error": "python-docx library not installed"}), 500
            except Exception as e:
                return jsonify({"error": f"Error reading Word file: {str(e)}"}), 400
        elif ext == "pdf":
            try:
                import PyPDF2
                with open(filepath, "rb") as pdf_file:
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    for page in pdf_reader.pages:
                        text_content += page.extract_text() + "\n"
            except ImportError as e:
                return jsonify({"error": "PyPDF2 library not installed"}), 500
            except Exception as e:
                return jsonify({"error": f"Error reading PDF file: {str(e)}"}), 400

        if not text_content.strip():
            return jsonify({"error": "No text content found in document"}), 400

        texts = [text_content.strip()]
        summaries = []

        avg_text_len = sum(len(t) for t in texts) / len(texts)
        avg_summary_len = sum(len(s) for s in summaries) / len(summaries) if summaries else 0

        return jsonify({
            "success": True,
            "num_documents": len(texts),
            "texts": texts,
            "summaries": summaries,
            "preview": [
                {"text": t[:200] + "..." if len(t) > 200 else t,
                 "summary": s[:150] + "..." if len(s) > 150 else s}
                for t, s in zip(texts[:5], summaries[:5])
            ],
            "stats": {
                "avg_text_length": round(avg_text_len),
                "avg_summary_length": round(avg_summary_len),
            }
        })

    except Exception as e:
        logger.error("Upload error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/preprocess", methods=["POST"])
def preprocess():
    """Run preprocessing step-by-step and return intermediate results."""
    try:
        data = request.get_json()
        texts = data.get("texts", [])

        if not texts:
            return jsonify({"error": "No texts provided"}), 400

        results = []
        for text in texts:
            original = text

            # Step 1: Case folding
            step1 = preprocessor.case_folding(text)

            # Step 2: Cleaning
            step2 = preprocessor.clean_text(step1)

            # Step 3: Sentence tokenization
            step3 = preprocessor.sentence_tokenize(step2)

            # Step 4: Word tokenization (on full cleaned text)
            step4 = preprocessor.word_tokenize(step2)

            # Step 5: Stopword removal
            step5 = preprocessor.remove_stopwords(step4)

            # Step 6: Stemming
            step6 = preprocessor.stem_tokens(step5)

            results.append({
                "original": original[:500] + ("..." if len(original) > 500 else ""),
                "case_folding": step1[:500] + ("..." if len(step1) > 500 else ""),
                "cleaning": step2[:500] + ("..." if len(step2) > 500 else ""),
                "sentences": step3[:10],
                "word_tokens": step4[:50],
                "after_stopword_removal": step5[:50],
                "after_stemming": step6[:50],
                "num_sentences": len(step3),
                "num_tokens_before": len(step4),
                "num_tokens_after": len(step5),
            })

        return jsonify({"success": True, "results": results})

    except Exception as e:
        logger.error("Preprocess error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/summarize", methods=["POST"])
def summarize():
    """Run extractive and abstractive summarization with detailed steps."""
    try:
        data = request.get_json()
        texts = data.get("texts", [])

        if not texts:
            return jsonify({"error": "No texts provided"}), 400

        result = {"success": True}

        # Extractive with detailed steps
        try:
            import numpy as np
            from sklearn.metrics.pairwise import cosine_similarity as cos_sim

            ext_summaries = []
            ext_details = []

            for text in texts:
                detail = {}

                # Step 1: Sentence extraction
                sentences = extractive_summarizer._get_sentences(text)
                detail["sentences"] = sentences
                detail["num_sentences"] = len(sentences)

                if not sentences:
                    ext_summaries.append("")
                    ext_details.append(detail)
                    continue

                n_target = extractive_summarizer.num_sentences
                if len(sentences) <= n_target:
                    summary = " ".join(sentences)
                    ext_summaries.append(summary)
                    detail["summary"] = summary
                    detail["note"] = "Jumlah kalimat kurang dari target"
                    ext_details.append(detail)
                    continue

                # Step 2: TF-IDF
                try:
                    tfidf_matrix = extractive_summarizer._build_tfidf_matrix(sentences)
                    detail["tfidf_shape"] = [int(tfidf_matrix.shape[0]), int(tfidf_matrix.shape[1])]
                    detail["num_features"] = int(tfidf_matrix.shape[1])
                except ValueError:
                    summary = " ".join(sentences[:n_target])
                    ext_summaries.append(summary)
                    detail["tfidf_error"] = "Gagal membangun TF-IDF"
                    ext_details.append(detail)
                    continue

                # Step 3: Cosine similarity
                sim_matrix = cos_sim(tfidf_matrix)
                n = len(sentences)
                upper_vals = sim_matrix[np.triu_indices(n, k=1)]
                detail["avg_similarity"] = round(float(np.mean(upper_vals)), 4) if len(upper_vals) > 0 else 0
                detail["max_similarity"] = round(float(np.max(upper_vals)), 4) if len(upper_vals) > 0 else 0
                pairs = []
                for i_idx in range(min(n, 20)):
                    for j_idx in range(i_idx + 1, min(n, 20)):
                        pairs.append({
                            "i": i_idx, "j": j_idx,
                            "sim": round(float(sim_matrix[i_idx][j_idx]), 4)
                        })
                pairs.sort(key=lambda x: x["sim"], reverse=True)
                detail["top_pairs"] = pairs[:8]

                # Step 4: PageRank
                graph = extractive_summarizer._build_similarity_graph(tfidf_matrix)
                scores = extractive_summarizer._rank_sentences(graph)

                ranked_indices = sorted(scores, key=scores.get, reverse=True)
                top_indices = sorted(ranked_indices[:n_target])

                sentence_scores = []
                for idx in range(len(sentences)):
                    sentence_scores.append({
                        "index": idx,
                        "sentence": sentences[idx][:200] + ("..." if len(sentences[idx]) > 200 else ""),
                        "score": round(float(scores[idx]), 6),
                        "rank": ranked_indices.index(idx) + 1,
                        "selected": idx in top_indices,
                    })
                detail["sentence_scores"] = sentence_scores
                detail["selected_indices"] = [int(i) for i in top_indices]
                detail["num_selected"] = len(top_indices)

                # Final summary
                summary = " ".join([sentences[i] for i in top_indices])
                ext_summaries.append(summary)
                detail["summary"] = summary
                ext_details.append(detail)

            result["extractive"] = ext_summaries
            result["extractive_details"] = ext_details
        except Exception as e:
            logger.error("Extractive error: %s", traceback.format_exc())
            result["extractive"] = None
            result["extractive_error"] = str(e)

        # Abstractive with model info
        try:
            abs_model = get_abstractive_summarizer()
            if abs_model is not None:
                abs_summaries = abs_model.batch_summarize(texts)
                result["abstractive"] = abs_summaries
                result["abstractive_details"] = {
                    "model_name": abs_model.model_name,
                    "device": str(abs_model.device),
                    "max_source_length": abs_model.max_source_length,
                    "max_target_length": abs_model.max_target_length,
                    "num_beams": abs_model.num_beams,
                    "num_parameters": f"{sum(p.numel() for p in abs_model.model.parameters()):,}" if abs_model.model else "N/A",
                }
            else:
                result["abstractive"] = None
                result["abstractive_error"] = (
                    "Model abstractive belum tersedia. "
                    "Jalankan training terlebih dahulu dengan: python main.py --mode train --model abstractive"
                )
        except Exception as e:
            logger.error("Abstractive error: %s", traceback.format_exc())
            result["abstractive"] = None
            result["abstractive_error"] = str(e)

        return jsonify(result)

    except Exception as e:
        logger.error("Summarize error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    """Run ROUGE evaluation on predictions vs references."""
    try:
        data = request.get_json()
        references = data.get("references", [])
        extractive_preds = data.get("extractive_preds")
        abstractive_preds = data.get("abstractive_preds")

        if not references:
            return jsonify({"error": "No reference summaries provided"}), 400

        result = {"success": True}

        ext_scores = None
        abs_scores = None

        if extractive_preds:
            ext_scores = evaluator.compute_rouge(extractive_preds, references)
            result["extractive_scores"] = ext_scores

        if abstractive_preds:
            abs_scores = evaluator.compute_rouge(abstractive_preds, references)
            result["abstractive_scores"] = abs_scores

        # Per-document ROUGE scores
        per_document = []
        for i in range(len(references)):
            doc = {"doc_id": i, "reference_preview": references[i][:150]}

            if extractive_preds and i < len(extractive_preds):
                doc["extractive_preview"] = extractive_preds[i][:150]
                sc = evaluator.scorer.score(references[i], extractive_preds[i])
                doc["ext"] = {
                    m: {
                        "p": round(sc[m].precision, 4),
                        "r": round(sc[m].recall, 4),
                        "f": round(sc[m].fmeasure, 4),
                    }
                    for m in config.ROUGE_METRICS
                }

            if abstractive_preds and i < len(abstractive_preds):
                doc["abstractive_preview"] = abstractive_preds[i][:150]
                sc = evaluator.scorer.score(references[i], abstractive_preds[i])
                doc["abs"] = {
                    m: {
                        "p": round(sc[m].precision, 4),
                        "r": round(sc[m].recall, 4),
                        "f": round(sc[m].fmeasure, 4),
                    }
                    for m in config.ROUGE_METRICS
                }

            per_document.append(doc)

        result["per_document"] = per_document

        # Determine best method
        ext_avg = None
        abs_avg = None
        if extractive_preds and ext_scores:
            ext_avg = sum(
                ext_scores[m]["fmeasure"] for m in config.ROUGE_METRICS
            ) / len(config.ROUGE_METRICS)
            result["extractive_avg_f1"] = round(ext_avg, 4)
        if abstractive_preds and abs_scores:
            abs_avg = sum(
                abs_scores[m]["fmeasure"] for m in config.ROUGE_METRICS
            ) / len(config.ROUGE_METRICS)
            result["abstractive_avg_f1"] = round(abs_avg, 4)

        if ext_avg is not None and abs_avg is not None:
            result["best_method"] = "Extractive" if ext_avg >= abs_avg else "Abstractive"
        elif ext_avg is not None:
            result["best_method"] = "Extractive"
        elif abs_avg is not None:
            result["best_method"] = "Abstractive"

        return jsonify(result)

    except Exception as e:
        logger.error("Evaluate error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/load-default", methods=["POST"])
def load_default_dataset():
    """Load the default dataset from data/raw/dataset.csv."""
    try:
        dataset_path = config.DATASET_PATH
        if not os.path.exists(dataset_path):
            return jsonify({"error": "Default dataset not found at " + dataset_path}), 404

        df = pd.read_csv(dataset_path)
        text_col = config.TEXT_COLUMN
        summary_col = config.SUMMARY_COLUMN

        if text_col not in df.columns or summary_col not in df.columns:
            return jsonify({"error": f"Dataset must have '{text_col}' and '{summary_col}' columns"}), 400

        df = df.dropna(subset=[text_col, summary_col])
        df = df[df[text_col].str.strip().astype(bool)]
        df = df[df[summary_col].str.strip().astype(bool)]

        if len(df) == 0:
            return jsonify({"error": "Dataset is empty after cleaning"}), 400

        texts = df[text_col].tolist()
        summaries = df[summary_col].tolist()

        avg_text_len = sum(len(str(t)) for t in texts) / len(texts)
        avg_summary_len = sum(len(str(s)) for s in summaries) / len(summaries)

        return jsonify({
            "success": True,
            "num_documents": len(texts),
            "texts": texts,
            "summaries": summaries,
            "preview": [
                {"text": str(t)[:200] + "..." if len(str(t)) > 200 else str(t),
                 "summary": str(s)[:150] + "..." if len(str(s)) > 150 else str(s)}
                for t, s in zip(texts[:5], summaries[:5])
            ],
            "stats": {
                "avg_text_length": round(avg_text_len),
                "avg_summary_length": round(avg_summary_len),
            }
        })
    except Exception as e:
        logger.error("Load default error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/process-text", methods=["POST"])
def process_single_text():
    """Process a single text through the full pipeline."""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        reference = data.get("reference", "").strip()

        if not text:
            return jsonify({"error": "No text provided"}), 400

        result = {"success": True}

        # Step 1: Preprocessing
        step1 = preprocessor.case_folding(text)
        step2 = preprocessor.clean_text(step1)
        step3 = preprocessor.sentence_tokenize(step2)
        step4 = preprocessor.word_tokenize(step2)
        step5 = preprocessor.remove_stopwords(step4)
        step6 = preprocessor.stem_tokens(step5)

        result["preprocessing"] = {
            "original": text[:500] + ("..." if len(text) > 500 else ""),
            "case_folding": step1[:500] + ("..." if len(step1) > 500 else ""),
            "cleaning": step2[:500] + ("..." if len(step2) > 500 else ""),
            "sentences": step3[:10],
            "word_tokens": step4[:50],
            "after_stopword_removal": step5[:50],
            "after_stemming": step6[:50],
            "num_sentences": len(step3),
            "num_tokens_before": len(step4),
            "num_tokens_after": len(step5),
        }

        # Step 2: Summarization
        try:
            ext_summary = extractive_summarizer.summarize(text)
            result["extractive_summary"] = ext_summary
        except Exception as e:
            result["extractive_summary"] = None
            result["extractive_error"] = str(e)

        try:
            abs_model = get_abstractive_summarizer()
            if abs_model is not None:
                abs_summary = abs_model.summarize(text)
                result["abstractive_summary"] = abs_summary
            else:
                result["abstractive_summary"] = None
                result["abstractive_error"] = (
                    "Model abstractive belum tersedia. "
                    "Jalankan training terlebih dahulu."
                )
        except Exception as e:
            result["abstractive_summary"] = None
            result["abstractive_error"] = str(e)

        # Step 3: Evaluation (only if reference is provided)
        if reference:
            preds_ext = [result.get("extractive_summary", "")] if result.get("extractive_summary") else None
            preds_abs = [result.get("abstractive_summary", "")] if result.get("abstractive_summary") else None
            refs = [reference]

            if preds_ext:
                result["extractive_scores"] = evaluator.compute_rouge(preds_ext, refs)
            if preds_abs:
                result["abstractive_scores"] = evaluator.compute_rouge(preds_abs, refs)

            if preds_ext and preds_abs:
                ext_avg = sum(
                    result["extractive_scores"][m]["fmeasure"] for m in config.ROUGE_METRICS
                ) / len(config.ROUGE_METRICS)
                abs_avg = sum(
                    result["abstractive_scores"][m]["fmeasure"] for m in config.ROUGE_METRICS
                ) / len(config.ROUGE_METRICS)
                result["best_method"] = "Extractive" if ext_avg >= abs_avg else "Abstractive"

        return jsonify(result)

    except Exception as e:
        logger.error("Process text error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/export-pdf", methods=["POST"])
def export_pdf():
    """Export summarization results as PDF."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        doc_name = data.get("doc_name", "Hasil_Summarization")
        extractive = data.get("extractive", "")
        abstractive = data.get("abstractive", "")
        eval_data = data.get("evaluation", None)
        
        # Validate inputs
        if not isinstance(extractive, str):
            extractive = str(extractive)
        if not isinstance(abstractive, str):
            abstractive = str(abstractive)
        
        # Generate PDF
        pdf_buffer = generate_summary_pdf(doc_name, extractive, abstractive, eval_data)
        
        # Return PDF file
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{doc_name.replace(' ', '_')}_summarization.pdf"
        )
    
    except Exception as e:
        logger.error("Export PDF error: %s", traceback.format_exc())
        return jsonify({"error": f"PDF generation failed: {str(e)}"}), 500


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting NLP Summarization Web App...")
    app.run(debug=True, host="0.0.0.0", port=3000, use_reloader=False, threaded=True)
