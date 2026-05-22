import io
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

class VisualizationHelper:
    """
    Utility class for generating clean, modern data visualizations using Matplotlib and Seaborn.
    Uses styling compatible with the dark theme of the Streamlit application.
    """
    
    # Theme color definitions matching application styling
    BG_COLOR = "#0F172A"       # Slate 900
    CARD_COLOR = "#1E293B"     # Slate 800
    TEXT_COLOR = "#F8FAFC"     # Slate 50
    PRIMARY_COLOR = "#4F46E5"  # Indigo 600
    SECONDARY_COLOR = "#06B6D4" # Cyan 500
    ACCENT_COLOR = "#10B981"    # Emerald 500
    MUTED_COLOR = "#64748B"     # Slate 500

    @classmethod
    def apply_dark_theme(cls):
        """Applies dark styles to matplotlib runtime configuration."""
        plt.style.use('dark_background')
        plt.rcParams['figure.facecolor'] = cls.BG_COLOR
        plt.rcParams['axes.facecolor'] = cls.CARD_COLOR
        plt.rcParams['axes.edgecolor'] = cls.MUTED_COLOR
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.color'] = '#334155'  # Slate 700
        plt.rcParams['grid.alpha'] = 0.5
        plt.rcParams['text.color'] = cls.TEXT_COLOR
        plt.rcParams['axes.labelcolor'] = cls.TEXT_COLOR
        plt.rcParams['xtick.color'] = cls.MUTED_COLOR
        plt.rcParams['ytick.color'] = cls.MUTED_COLOR
        plt.rcParams['font.family'] = 'sans-serif'

    @classmethod
    def plot_study_hours_vs_marks(cls, df: pd.DataFrame) -> plt.Figure:
        """Generates a scatter plot of Study Hours vs Final Marks with a regression line."""
        cls.apply_dark_theme()
        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Scatter Plot
        sns.scatterplot(
            data=df, 
            x="Study_Hours", 
            y="Final_Marks", 
            color=cls.SECONDARY_COLOR, 
            alpha=0.7, 
            edgecolor=cls.BG_COLOR,
            s=60,
            ax=ax,
            label="Students Data"
        )
        
        # Fit a trendline (regression line)
        if len(df) > 1:
            try:
                x_vals = df["Study_Hours"].values
                y_vals = df["Final_Marks"].values
                m, c = np.polyfit(x_vals, y_vals, 1)
                x_range = np.linspace(x_vals.min(), x_vals.max(), 100)
                ax.plot(
                    x_range, 
                    m * x_range + c, 
                    color=cls.PRIMARY_COLOR, 
                    linestyle='--', 
                    linewidth=2.5,
                    label=f"Trendline (Slope: {m:.2f})"
                )
            except Exception:
                pass
                
        ax.set_title("Study Hours vs. Predicted Final Marks", fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Study Hours per Day", fontsize=11, labelpad=10)
        ax.set_ylabel("Final Marks (Out of 100)", fontsize=11, labelpad=10)
        ax.legend(facecolor=cls.CARD_COLOR, edgecolor=cls.MUTED_COLOR)
        ax.set_xlim(0, 13)
        ax.set_ylim(0, 105)
        
        plt.tight_layout()
        return fig

    @classmethod
    def plot_correlation_heatmap(cls, df: pd.DataFrame) -> plt.Figure:
        """Generates a correlation heatmap of all academic and lifestyle variables."""
        cls.apply_dark_theme()
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Calculate correlation
        corr = df.corr()
        
        # Generate custom mask for the upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        # Generate custom diverging colormap matching theme
        cmap = sns.diverging_palette(240, 140, as_cmap=True, s=90, l=50, dark=0.15)
        
        sns.heatmap(
            corr, 
            mask=mask, 
            cmap=cmap, 
            vmax=1.0, 
            vmin=-1.0,
            center=0, 
            square=True, 
            linewidths=.5, 
            cbar_kws={"shrink": .8},
            annot=True,
            fmt=".2f",
            annot_kws={"size": 10, "weight": "bold"},
            ax=ax
        )
        
        ax.set_title("Academic & Lifestyle Feature Correlation Map", fontsize=14, fontweight='bold', pad=15)
        
        # Clean labels
        labels = [col.replace("_", " ") for col in corr.columns]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(labels, rotation=0, fontsize=9)
        
        plt.tight_layout()
        return fig

    @classmethod
    def plot_feature_importance(cls, df_importance: pd.DataFrame, model_type: str) -> plt.Figure:
        """Generates a horizontal bar chart showing feature importances."""
        cls.apply_dark_theme()
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Generate bar color gradient
        colors_list = [cls.PRIMARY_COLOR if i == 0 else cls.SECONDARY_COLOR for i in range(len(df_importance))]
        
        sns.barplot(
            data=df_importance,
            x="Importance",
            y="Feature",
            palette=colors_list,
            hue="Feature",
            legend=False,
            ax=ax
        )
        
        ax.set_title(f"Feature Influence Weights - {model_type}", fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Relative Importance / Influence %", fontsize=11, labelpad=10)
        ax.set_ylabel("", fontsize=11)
        ax.set_xlim(0, max(100.0, df_importance["Importance"].max() + 10.0))
        
        # Add labels to the ends of the bars
        for index, value in enumerate(df_importance["Importance"]):
            ax.text(
                value + 1.0, 
                index, 
                f"{value}%", 
                va='center', 
                ha='left', 
                color=cls.TEXT_COLOR, 
                fontweight='bold',
                fontsize=10
            )
            
        plt.tight_layout()
        return fig

    @classmethod
    def plot_model_comparison(cls, comparison_results: Dict[str, Dict[str, float]], metric: str = "R2_Score") -> plt.Figure:
        """Generates a side-by-side model comparison bar chart for selected metric."""
        cls.apply_dark_theme()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        
        models = list(comparison_results.keys())
        values = [comparison_results[model].get(metric, 0.0) for model in models]
        
        # Adjust names and display titles based on metric
        metric_title = "R² Score (Goodness of Fit)" if metric == "R2_Score" else metric
        if metric == "R2_Score":
            # Scale R2 score values to percentage for visualization if desired
            values = [val * 100 for val in values]
            metric_title = "R² Score (%)"
            
        # Draw bars
        bars = ax.bar(
            models, 
            values, 
            color=[cls.PRIMARY_COLOR, cls.SECONDARY_COLOR, cls.ACCENT_COLOR],
            width=0.4,
            edgecolor=cls.BG_COLOR
        )
        
        ax.set_title(f"Model Comparison - {metric_title}", fontsize=14, fontweight='bold', pad=15)
        ax.set_ylabel(metric_title, fontsize=11, labelpad=10)
        
        # Add labels on top of the bars
        for bar in bars:
            height = bar.get_height()
            label_val = f"{height:.1f}%" if metric == "R2_Score" else f"{height:.3f}"
            ax.text(
                bar.get_x() + bar.get_width()/2., 
                height + (max(values)*0.02), 
                label_val, 
                ha='center', 
                va='bottom', 
                color=cls.TEXT_COLOR,
                fontweight='bold'
            )
            
        # Add slight padding to the top of the chart limits
        ax.set_ylim(0, max(values) * 1.15)
        
        plt.tight_layout()
        return fig


class PDFReportGenerator:
    """
    Utility class that handles generation of a professionally-designed PDF report 
    summarizing student inputs and ML model predictions.
    """
    
    @staticmethod
    def generate_report(
        student_name: str,
        inputs: Dict[str, Any],
        predicted_marks: float,
        model_type: str,
        metrics: Dict[str, float]
    ) -> bytes:
        """
        Creates a PDF document containing the prediction parameters, results, 
        and model details. Returns a bytes object suitable for downloading.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54
        )
        
        styles = getSampleStyleSheet()
        
        # Custom PDF Styles (Professional Corporate Navy/Indigo Theme)
        primary_color = colors.HexColor("#4F46E5")  # Indigo
        dark_neutral = colors.HexColor("#0F172A")   # Slate 900
        muted_neutral = colors.HexColor("#475569")  # Slate 600
        light_bg = colors.HexColor("#F8FAFC")       # Slate 50
        border_color = colors.HexColor("#E2E8F0")   # Slate 200
        
        title_style = ParagraphStyle(
            name="ReportTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=24,
            textColor=primary_color,
            spaceAfter=8
        )
        
        subtitle_style = ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            textColor=muted_neutral,
            spaceAfter=25
        )
        
        heading_style = ParagraphStyle(
            name="SectionHeading",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=16,
            textColor=dark_neutral,
            spaceBefore=15,
            spaceAfter=10
        )
        
        body_style = ParagraphStyle(
            name="ReportBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            textColor=dark_neutral,
            leading=14
        )
        
        bold_body_style = ParagraphStyle(
            name="ReportBodyBold",
            parent=body_style,
            fontName="Helvetica-Bold"
        )
        
        result_title_style = ParagraphStyle(
            name="ResultTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=colors.HexColor("#059669"), # Emerald 600
            alignment=1, # Center
            spaceAfter=5
        )
        
        result_value_style = ParagraphStyle(
            name="ResultValue",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=36,
            textColor=primary_color,
            alignment=1, # Center
            spaceAfter=15
        )
        
        footer_style = ParagraphStyle(
            name="ReportFooter",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            textColor=muted_neutral,
            alignment=1
        )
        
        story = []
        
        # 1. Header Section
        story.append(Paragraph("Student Marks Prediction Report", title_style))
        story.append(Paragraph(f"Generated on {datetime.datetime.now().strftime('%B %d, %Y at %I:%M %p')}", subtitle_style))
        story.append(Spacer(1, 10))
        
        # 2. Main Result Callout Card
        # Setup Pass/Risk Status
        score_status = "Excellent Standings" if predicted_marks >= 85 else \
                       "Good Standings" if predicted_marks >= 70 else \
                       "Satisfactory Standings" if predicted_marks >= 50 else \
                       "Academic Intervention Recommended"
        
        status_color = colors.HexColor("#10B981") if predicted_marks >= 70 else \
                       colors.HexColor("#F59E0B") if predicted_marks >= 50 else \
                       colors.HexColor("#EF4444")
                       
        result_card_data = [
            [Paragraph("PREDICTED EXAM SCORE", result_title_style)],
            [Paragraph(f"{predicted_marks:.1f} / 100", result_value_style)],
            [Paragraph(f"Status: <b><font color='{status_color}'>{score_status}</font></b>", ParagraphStyle(name="CardStatus", parent=body_style, alignment=1))]
        ]
        
        result_card_table = Table(result_card_data, colWidths=[doc.width])
        result_card_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), light_bg),
            ('BOX', (0, 0), (-1, -1), 1.5, primary_color),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 20),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 20),
        ]))
        
        story.append(result_card_table)
        story.append(Spacer(1, 25))
        
        # 3. Student Details and Input Parameters
        story.append(Paragraph("Student Input Profiles", heading_style))
        
        student_info = [
            ["Parameter", "Value", "Academic Indicator Description"],
            ["Student Name", student_name, "Registered identifier for report compilation."],
            ["Study Hours", f"{inputs['Study_Hours']:.1f} hrs/day", "Daily duration dedicated to independent studying."],
            ["Attendance", f"{inputs['Attendance']:.1f}%", "Percentage of classes attended during the semester."],
            ["Sleep Hours", f"{inputs['Sleep_Hours']:.1f} hrs/night", "Average duration of nighttime sleep."],
            ["Previous Marks", f"{inputs['Previous_Marks']:.1f} / 100", "Result scored in the previous examination cycle."],
            ["Assignments Completed", f"{inputs['Assignments_Completed']} / 15", "Number of homework assignments fully completed."]
        ]
        
        input_table_data = []
        for idx, row in enumerate(student_info):
            if idx == 0:
                input_table_data.append([Paragraph(f"<b>{cell}</b>", bold_body_style) for cell in row])
            else:
                input_table_data.append([
                    Paragraph(row[0], bold_body_style),
                    Paragraph(row[1], body_style),
                    Paragraph(row[2], ParagraphStyle(name=f"Desc_{idx}", parent=body_style, textColor=muted_neutral))
                ])
                
        input_table = Table(input_table_data, colWidths=[2.0 * inch, 1.25 * inch, 3.25 * inch])
        input_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, border_color),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, light_bg])
        ]))
        
        story.append(input_table)
        story.append(Spacer(1, 20))
        
        # 4. Model Analytics (For Transparency)
        story.append(Paragraph("Predictive Model Performance Insights", heading_style))
        story.append(Paragraph(
            f"Predictions are generated using a machine learning <b>{model_type}</b> model. "
            f"The training metrics below outline the historical validation bounds of this model:",
            body_style
        ))
        story.append(Spacer(1, 8))
        
        model_metrics_data = [
            [
                Paragraph("<b>R² Score (Accuracy)</b>", bold_body_style), 
                Paragraph(f"{metrics.get('Accuracy', 0.0)}%", body_style),
                Paragraph("<b>Mean Absolute Error (MAE)</b>", bold_body_style), 
                Paragraph(f"{metrics.get('MAE', 0.0)} marks", body_style)
            ],
            [
                Paragraph("<b>Root Mean Sq. Error (RMSE)</b>", bold_body_style), 
                Paragraph(f"{metrics.get('RMSE', 0.0)} marks", body_style),
                Paragraph("<b>Mean Squared Error (MSE)</b>", bold_body_style), 
                Paragraph(f"{metrics.get('MSE', 0.0)}", body_style)
            ]
        ]
        
        metrics_table = Table(model_metrics_data, colWidths=[2.2 * inch, 1.0 * inch, 2.2 * inch, 1.1 * inch])
        metrics_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, border_color),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, -1), light_bg),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        
        story.append(metrics_table)
        story.append(Spacer(1, 40))
        
        # 5. Disclaimer / Footer
        story.append(Paragraph(
            "Disclaimer: This prediction is generated by a statistical machine learning algorithm. "
            "Actual academic performance is subject to individual exam preparation, health conditions, and situational variables. "
            "This report is intended for advisory and analytical purposes only.",
            footer_style
        ))
        
        # Build Document
        doc.build(story)
        
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
