from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file
)

import numpy as np
import io
import datetime
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from database import (
    get_stock_data,
    get_available_tickers,
    get_database_status
)

from calculations import (
    calculate_all_periods,
    calculate_groups_analysis
)


app = Flask(__name__)


# ============================================================
# HELPERS
# ============================================================

def clean_value(value):
    if value is None:
        return None

    if isinstance(value, (np.integer, int)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        if np.isnan(value) or not np.isfinite(value):
            return None
        return float(value)

    return value


def clean_dict(data):
    if isinstance(data, dict):
        return {
            str(key): clean_dict(value)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [
            clean_dict(value)
            for value in data
        ]

    return clean_value(data)


# ============================================================
# MAIN PAGE
# ============================================================

@app.route("/")
def index():
    try:
        tickers = get_available_tickers()
    except Exception as e:
        print("Database error:", e)
        tickers = []

    return render_template(
        "index.html",
        tickers=tickers
    )


# ============================================================
# SINGLE ASSET CALCULATION
# ============================================================

@app.route("/api/calculate", methods=["POST"])
def calculate():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Пустой запрос."}), 400

        stock = str(data.get("stock", "")).strip().upper()
        benchmark = str(data.get("benchmark", "")).strip().upper()
        benchmark_move = data.get("benchmark_move", 0.01)
        asset_move = data.get("asset_move")

        try:
            benchmark_move = float(benchmark_move)
        except (TypeError, ValueError):
            return jsonify({"error": "Некорректное движение benchmark."}), 400

        if asset_move is not None:
            try:
                asset_move = float(asset_move)
            except (TypeError, ValueError):
                return jsonify({"error": "Некорректное движение акции."}), 400

        if not stock:
            return jsonify({"error": "Не указана акция."}), 400

        if not benchmark:
            return jsonify({"error": "Не указан benchmark."}), 400

        if stock == benchmark:
            return jsonify({"error": "Акции должны быть разными."}), 400

        df = get_stock_data(stock, benchmark)
        if df is None or df.empty:
            return jsonify({"error": "Данные не найдены."}), 404

        results, _ = calculate_all_periods(
            df,
            stock,
            benchmark,
            benchmark_move=benchmark_move,
            asset_move=asset_move
        )

        return jsonify({
            "stock": stock,
            "benchmark": benchmark,
            "benchmark_move": benchmark_move,
            "asset_move": asset_move,
            "results": clean_dict(results),
            "chart": []
        })

    except Exception as e:
        print("Calculation error:", e)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ============================================================
# GROUP / BATCH ANALYSIS (UP TO 300+ TICKERS)
# ============================================================

@app.route("/api/calculate-groups", methods=["POST"])
def calculate_groups():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Пустой запрос."}), 400

        groups = data.get("groups")
        benchmark = data.get("benchmark") or data.get("reference")
        period = data.get("period") or "1y"
        benchmark_move = data.get("benchmark_move", 0.01)
        asset_moves = data.get("asset_moves", {})

        try:
            benchmark_move = float(benchmark_move)
        except (TypeError, ValueError):
            return jsonify({"error": "Некорректное движение benchmark."}), 400

        if not groups or not isinstance(groups, dict):
            return jsonify({"error": "Добавьте хотя бы одну группу с тикерами."}), 400

        if not benchmark:
            return jsonify({"error": "Не указан Market Asset (Benchmark)."}), 400

        benchmark = str(benchmark).strip().upper()

        # Clean Groups & Tickers
        cleaned_groups = {}
        all_requested_tickers = []

        for group_name, tickers in groups.items():
            if not isinstance(tickers, list):
                continue

            clean_tickers = []
            for ticker in tickers:
                if not isinstance(ticker, str):
                    continue
                ticker = ticker.strip().upper()
                if ticker and ticker != benchmark and ticker not in clean_tickers:
                    clean_tickers.append(ticker)
                    if ticker not in all_requested_tickers:
                        all_requested_tickers.append(ticker)

            if clean_tickers:
                name = str(group_name).strip() or "Group"
                cleaned_groups[name] = clean_tickers

        if not cleaned_groups or not all_requested_tickers:
            return jsonify({"error": "Нет валидных тикеров для анализа."}), 400

        all_symbols = list(dict.fromkeys(all_requested_tickers + [benchmark]))

        # Fetch Data from Database
        df = get_stock_data(*all_symbols)
        if df is None or df.empty:
            return jsonify({"error": "Данные для указанных тикеров не найдены в базе данных."}), 404

        available_tickers = set(
            df["ticker"].astype(str).str.strip().str.upper().unique()
        )

        if benchmark not in available_tickers:
            return jsonify({
                "error": f"Market Asset '{benchmark}' не найден в базе данных. Проверьте правильность тикера."
            }), 404

        # Check missing tickers (graceful handling for 300+ batch)
        missing_tickers = [
            ticker for ticker in all_requested_tickers
            if ticker not in available_tickers
        ]

        # Filter groups to only available tickers
        active_groups = {}
        for g_name, t_list in cleaned_groups.items():
            valid_t = [t for t in t_list if t in available_tickers]
            if valid_t:
                active_groups[g_name] = valid_t

        if not active_groups:
            return jsonify({
                "error": "Ни один из указанных тикеров не найден в базе данных.",
                "missing": missing_tickers
            }), 404

        # Clean Asset Moves
        if not isinstance(asset_moves, dict):
            asset_moves = {}

        cleaned_asset_moves = {}
        for ticker, move in asset_moves.items():
            ticker = str(ticker).strip().upper()
            try:
                move = float(move)
            except (TypeError, ValueError):
                continue
            if np.isfinite(move):
                cleaned_asset_moves[ticker] = move

        # Run Vectorized Group Analysis
        analysis = calculate_groups_analysis(
            df=df,
            groups=active_groups,
            benchmark=benchmark,
            period=period,
            benchmark_move=benchmark_move,
            asset_moves=cleaned_asset_moves
        )

        warning_message = None
        if missing_tickers:
            warning_message = (
                f"Анализ выполнен для {len(available_tickers) - 1} из {len(all_requested_tickers)} тикеров. "
                f"Пропущено {len(missing_tickers)} тикеров (нет в БД): {', '.join(missing_tickers[:8])}"
                + (f" и ещё {len(missing_tickers) - 8}..." if len(missing_tickers) > 8 else "")
            )

        response = {
            "groups": active_groups,
            "benchmark": benchmark,
            "reference": benchmark,
            "benchmark_move": benchmark_move,
            "asset_moves": cleaned_asset_moves,
            "tickers": analysis.get("tickers", []),
            "period": analysis.get("period", period),
            "period_start": analysis.get("period_start"),
            "period_end": analysis.get("period_end"),
            "correlation": clean_dict(analysis.get("correlation", {})),
            "beta": clean_dict(analysis.get("beta", {})),
            "benchmark_beta": clean_dict(analysis.get("benchmark_beta", {})),
            "expected_range": clean_dict(analysis.get("expected_range", {})),
            "group_summary": clean_dict(analysis.get("group_summary", {})),
            "missing_tickers": missing_tickers,
            "warning": warning_message,
            "total_requested": len(all_requested_tickers),
            "total_analyzed": len(analysis.get("tickers", []))
        }

        return jsonify(response)

    except Exception as e:
        print("Group calculation error:", e)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ============================================================
# EXPORT FILTERED CORRELATION RESULTS TO EXCEL (.XLSX)
# ============================================================

@app.route("/api/export-excel", methods=["POST"])
def export_excel():
    try:
        data = request.get_json() or {}

        rows = data.get("rows", [])
        benchmark = str(data.get("benchmark", "")).strip().upper() or "BENCHMARK"
        period = str(data.get("period", "1y"))
        benchmark_move = data.get("benchmark_move")
        filter_label = str(data.get("filter_label", "All Assets")).strip()

        if not isinstance(rows, list) or not rows:
            return jsonify({"error": "Нет результатов для экспорта в Excel."}), 400

        wb = openpyxl.Workbook()

        # ========================================================
        # SHEET 1: Correlation Analysis Table
        # ========================================================
        ws1 = wb.active
        ws1.title = "Correlation Analysis"

        headers = [
            "Ticker",
            "Correlation",
            "Beta",
            "Expected Move",
            "Actual Move",
            "Difference",
            "Normalized Diff",
            "Daily Volatility",
            "Residual Volatility",
            "Observations",
            "Benchmark",
            "Period"
        ]

        ws1.append(headers)

        # Style definitions
        header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        border_thin = Side(border_style="thin", color="E2E8F0")
        cell_border = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_thin)

        # Correlation fills
        fill_high_pos = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid") # soft green
        fill_mod_pos = PatternFill(start_color="F0FDF4", end_color="F0FDF4", fill_type="solid")  # light green
        fill_high_neg = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid") # soft red
        fill_mod_neg = PatternFill(start_color="FEF2F2", end_color="FEF2F2", fill_type="solid")  # light red

        # Format header row
        ws1.row_dimensions[1].height = 26
        for col_num in range(1, len(headers) + 1):
            cell = ws1.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            cell.border = cell_border

        # Populate Data Rows
        for row_idx, r in enumerate(rows, start=2):
            ticker = str(r.get("ticker", "")).strip().upper()
            corr = clean_value(r.get("correlation"))
            beta_val = clean_value(r.get("beta"))
            exp_move = clean_value(r.get("expected_move"))
            act_move = clean_value(r.get("actual_move"))
            diff = clean_value(r.get("difference"))
            norm = clean_value(r.get("normalized"))
            vol = clean_value(r.get("volatility"))
            res_vol = clean_value(r.get("residual_volatility"))
            obs = clean_value(r.get("observations"))

            row_data = [
                ticker,
                corr,
                beta_val,
                exp_move,
                act_move,
                diff,
                norm,
                vol,
                res_vol,
                obs,
                benchmark,
                period
            ]
            ws1.append(row_data)
            ws1.row_dimensions[row_idx].height = 20

            # Cell Formatting
            # A: Ticker
            c_ticker = ws1.cell(row=row_idx, column=1)
            c_ticker.alignment = Alignment(horizontal="center", vertical="center")
            c_ticker.font = Font(name="Calibri", size=10, bold=True)
            c_ticker.border = cell_border

            # B: Correlation
            c_corr = ws1.cell(row=row_idx, column=2)
            c_corr.alignment = Alignment(horizontal="right", vertical="center")
            c_corr.border = cell_border
            if corr is not None:
                c_corr.number_format = "0.000"
                if corr >= 0.50:
                    c_corr.fill = fill_high_pos
                    c_corr.font = Font(name="Calibri", size=10, bold=True, color="166534")
                elif corr >= 0.20:
                    c_corr.fill = fill_mod_pos
                    c_corr.font = Font(name="Calibri", size=10, color="15803D")
                elif corr <= -0.50:
                    c_corr.fill = fill_high_neg
                    c_corr.font = Font(name="Calibri", size=10, bold=True, color="991B1B")
                elif corr < 0:
                    c_corr.fill = fill_mod_neg
                    c_corr.font = Font(name="Calibri", size=10, color="B91C1C")

            # C: Beta
            c_beta = ws1.cell(row=row_idx, column=3)
            c_beta.alignment = Alignment(horizontal="right", vertical="center")
            c_beta.border = cell_border
            if beta_val is not None:
                c_beta.number_format = "0.000"

            # D: Expected Move (%)
            c_exp = ws1.cell(row=row_idx, column=4)
            c_exp.alignment = Alignment(horizontal="right", vertical="center")
            c_exp.border = cell_border
            if exp_move is not None:
                c_exp.number_format = "0.00%"

            # E: Actual Move (%)
            c_act = ws1.cell(row=row_idx, column=5)
            c_act.alignment = Alignment(horizontal="right", vertical="center")
            c_act.border = cell_border
            if act_move is not None:
                c_act.number_format = "0.00%"

            # F: Difference (%)
            c_diff = ws1.cell(row=row_idx, column=6)
            c_diff.alignment = Alignment(horizontal="right", vertical="center")
            c_diff.border = cell_border
            if diff is not None:
                c_diff.number_format = "0.00%"
                if diff > 0:
                    c_diff.font = Font(name="Calibri", size=10, color="16A34A")
                elif diff < 0:
                    c_diff.font = Font(name="Calibri", size=10, color="DC2626")

            # G: Normalized Diff
            c_norm = ws1.cell(row=row_idx, column=7)
            c_norm.alignment = Alignment(horizontal="right", vertical="center")
            c_norm.border = cell_border
            if norm is not None:
                c_norm.number_format = "0.00"

            # H: Daily Volatility (%)
            c_vol = ws1.cell(row=row_idx, column=8)
            c_vol.alignment = Alignment(horizontal="right", vertical="center")
            c_vol.border = cell_border
            if vol is not None:
                c_vol.number_format = "0.00%"

            # I: Residual Volatility (%)
            c_res = ws1.cell(row=row_idx, column=9)
            c_res.alignment = Alignment(horizontal="right", vertical="center")
            c_res.border = cell_border
            if res_vol is not None:
                c_res.number_format = "0.00%"

            # J: Observations
            c_obs = ws1.cell(row=row_idx, column=10)
            c_obs.alignment = Alignment(horizontal="center", vertical="center")
            c_obs.border = cell_border
            if obs is not None:
                c_obs.number_format = "#,##0"

            # K: Benchmark
            c_bm = ws1.cell(row=row_idx, column=11)
            c_bm.alignment = Alignment(horizontal="center", vertical="center")
            c_bm.border = cell_border

            # L: Period
            c_per = ws1.cell(row=row_idx, column=12)
            c_per.alignment = Alignment(horizontal="center", vertical="center")
            c_per.border = cell_border

        # Freeze Header & Enable Filters
        ws1.freeze_panes = "A2"
        ws1.auto_filter.ref = f"A1:L{len(rows) + 1}"

        # Optimized column widths
        col_widths = {
            "A": 12, # Ticker
            "B": 15, # Correlation
            "C": 12, # Beta
            "D": 16, # Expected Move
            "E": 15, # Actual Move
            "F": 15, # Difference
            "G": 16, # Normalized Diff
            "H": 16, # Daily Volatility
            "I": 18, # Residual Volatility
            "J": 14, # Observations
            "K": 13, # Benchmark
            "L": 11  # Period
        }
        for col_letter, width in col_widths.items():
            ws1.column_dimensions[col_letter].width = width

        # ========================================================
        # SHEET 2: Summary & Export Metadata
        # ========================================================
        ws2 = wb.create_sheet(title="Summary & Metadata")
        ws2.views.sheetView[0].showGridLines = True

        ws2.append(["Stock Correlation & Portfolio Analytics Summary"])
        ws2.cell(row=1, column=1).font = Font(name="Calibri", size=14, bold=True, color="1E293B")
        ws2.append([])

        # Calculate summary statistics
        corrs = [clean_value(r.get("correlation")) for r in rows if clean_value(r.get("correlation")) is not None]
        betas = [clean_value(r.get("beta")) for r in rows if clean_value(r.get("beta")) is not None]

        avg_corr = float(np.mean(corrs)) if corrs else None
        avg_beta = float(np.mean(betas)) if betas else None

        metadata_rows = [
            ["Market Benchmark", benchmark],
            ["Analysis Period", period],
            ["Filter Criteria", filter_label],
            ["Exported Assets Count", len(rows)],
            ["Average Correlation", f"{avg_corr:.3f}" if avg_corr is not None else "—"],
            ["Average Beta", f"{avg_beta:.3f}" if avg_beta is not None else "—"],
            ["Export Timestamp (UTC)", datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")]
        ]

        meta_label_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
        meta_label_font = Font(name="Calibri", size=10, bold=True, color="334155")

        for row_data in metadata_rows:
            ws2.append(row_data)
            curr_row = ws2.max_row
            cell_lbl = ws2.cell(row=curr_row, column=1)
            cell_val = ws2.cell(row=curr_row, column=2)

            cell_lbl.fill = meta_label_fill
            cell_lbl.font = meta_label_font
            cell_lbl.border = cell_border

            cell_val.font = Font(name="Calibri", size=10)
            cell_val.border = cell_border

        ws2.column_dimensions["A"].width = 24
        ws2.column_dimensions["B"].width = 30

        # Save workbook to memory
        output = io.BytesIO()
        wb.save(output)
        output.seek(0)

        clean_bm = "".join(c for c in benchmark if c.isalnum()) or "benchmark"
        clean_period = "".join(c for c in period if c.isalnum()) or "1y"
        filename = f"correlation_{clean_bm}_{clean_period}.xlsx"

        return send_file(
            output,
            as_attachment=True,
            download_name=filename,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except Exception as e:
        print("Excel export error:", e)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ============================================================
# DATABASE STATUS
# ============================================================

@app.route("/api/db-status")
def db_status():
    try:
        return jsonify(get_database_status())
    except Exception as e:
        return jsonify({
            "online": False,
            "source": "error",
            "message": str(e)
        }), 500


# ============================================================
# TICKERS LIST
# ============================================================

@app.route("/api/tickers")
def tickers():
    try:
        return jsonify(get_available_tickers())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================================
# SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=8000,
        debug=True
    )