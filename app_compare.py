import datetime
import hashlib
import json
import time
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import BayesianRidge, Lasso, Ridge
from sklearn.preprocessing import StandardScaler
import streamlit as st

# 日本語フォント対応設定
try:
  import japanize_matplotlib
except ImportError:
  plt.rcParams["font.sans-serif"] = [
      "IPAexGothic",
      "IPAGothic",
      "Noto Sans CJK JP",
      "DejaVu Sans",
  ]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# ★ ここに Google Apps Script (GAS) のウェブアプリURLを貼り付けてください
# （Streamlit Cloud の Secrets に GAS_WEBAPP_URL を設定している場合はそちらが優先されます）
# ==============================================================================
DEFAULT_GAS_URL = "https://script.google.com/macros/s/AKfycbwU8eS31ocrvBX-C5vbK-CsFRqJVLpYYySTWiQpLvs4VJ4cMmT79bTzUJraglKWT48/exec"

try:
  GAS_WEBAPP_URL = st.secrets.get("GAS_WEBAPP_URL", DEFAULT_GAS_URL)
except Exception:
  GAS_WEBAPP_URL = DEFAULT_GAS_URL

SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/1f_Xd7KpQ2od3_kw7aUM8jH12ZD8E_doww7VBA9MeUDc/export?format=csv&gid=857912218"

JST = datetime.timezone(datetime.timedelta(hours=9))

DEFAULT_BASELINE = {
    "health_score": 7,
    "sleep_hours": 6.5,
    "meal_count": 3,
    "exercise_score": 3,
    "class_count": 2,
    "work_hours": 0.0,
    "has_task": 1,
    "task_unaccomplished_rate": 5,
    "task_deadline_days": 5,
}

# モデル定義（表示名, 短縮名, historyシート列名, グラフスタイル）
MODEL_SPECS = [
    (
        "LightGBM",
        "LightGBM",
        "pred_LightGBM",
        {"color": "#1f77b4", "marker": "o", "linestyle": "-", "markersize": 8},
    ),
    (
        "ラッソ回帰 (Lasso)",
        "Lasso",
        "pred_Lasso",
        {"color": "#d62728", "marker": "s", "linestyle": "--", "markersize": 7},
    ),
    (
        "リッジ回帰 (Ridge)",
        "Ridge",
        "pred_Ridge",
        {"color": "#9467bd", "marker": "^", "linestyle": "-.", "markersize": 7},
    ),
    (
        "ベイズ線形回帰 (BayesianRidge)",
        "Bayesian\nRidge",
        "pred_BayesianRidge",
        {"color": "#ff7f0e", "marker": "D", "linestyle": ":", "markersize": 6},
    ),
]
MODEL_NAMES = [spec[0] for spec in MODEL_SPECS]
MODEL_SHORT_NAMES = {spec[0]: spec[1] for spec in MODEL_SPECS}
MODEL_PRED_COL = {spec[0]: spec[2] for spec in MODEL_SPECS}
MODEL_STYLES = {spec[0]: spec[3] for spec in MODEL_SPECS}
HISTORY_COLS = ["date", "actual_mood"] + [spec[2] for spec in MODEL_SPECS]

st.set_page_config(
    page_title="大学生向け メンタル不調・気分予測AI",
    page_icon="🧠",
    layout="wide",
)


# ==============================================================================
# 評価指標（MAE / RMSE / SMAPE）の計算関数
# ==============================================================================
def calc_metrics(y_true, y_pred):
  y_true = np.array(y_true, dtype=float)
  y_pred = np.array(y_pred, dtype=float)

  mae = np.mean(np.abs(y_true - y_pred))
  rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
  denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
  smape_terms = np.divide(
      np.abs(y_true - y_pred),
      denom,
      out=np.zeros_like(denom, dtype=float),
      where=denom != 0,
  )
  smape = np.mean(smape_terms) * 100.0
  return round(float(mae), 3), round(float(rmse), 3), round(float(smape), 2)


# ==============================================================================
# セキュリティ（ハッシュ化）＆ GAS通信関数
# ==============================================================================
def make_anon_id(email: str) -> str:
  clean_email = email.strip().lower()
  return "user_" + hashlib.sha256(clean_email.encode("utf-8")).hexdigest()[:16]


def make_pass_hash(password: str) -> str:
  salted = "mental_app_salt_" + password
  return hashlib.sha256(salted.encode("utf-8")).hexdigest()


def fetch_users_from_gas():
  if not GAS_WEBAPP_URL.startswith("http"):
    return {}
  try:
    res = requests.get(
        GAS_WEBAPP_URL, params={"action": "get_users"}, timeout=15
    )
    rows = res.json()
    users = {}
    for row in rows[1:]:
      if len(row) >= 2 and row[0]:
        aid = str(row[0]).strip()
        phash = str(row[1]).strip()
        baseline = DEFAULT_BASELINE.copy()
        if len(row) >= 4 and row[3]:
          try:
            parsed = (
                json.loads(row[3]) if isinstance(row[3], str) else row[3]
            )
            if isinstance(parsed, dict):
              baseline.update(parsed)
          except Exception:
            pass
        users[aid] = {"pass_hash": phash, "baseline": baseline}
    return users
  except Exception:
    return {}


def register_user_to_gas(anon_id: str, pass_hash: str, baseline: dict):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas"
  now_str = datetime.datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
  payload = {
      "action": "register",
      "anon_id": anon_id,
      "pass_hash": pass_hash,
      "created_at": now_str,
      "baseline": baseline,
  }
  res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=15)
  return res.json().get("status", "error")


def update_baseline_to_gas(anon_id: str, baseline: dict):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas"
  try:
    payload = {
        "action": "update_baseline",
        "anon_id": anon_id,
        "baseline": baseline,
    }
    res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=15)
    return res.json().get("status", "error")
  except Exception:
    return "error"


def save_record_to_gas(record_dict: dict):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas", "GAS_WEBAPP_URL が未設定です。"
  try:
    payload = {"action": "add_record", "record": record_dict}
    res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=15)
    data = res.json()
    return data.get("status", "error"), str(data)
  except Exception as e:
    return "error", str(e)


@st.cache_data(ttl=300)
def fetch_history_from_gas(anon_id: str):
  if not GAS_WEBAPP_URL.startswith("http"):
    return pd.DataFrame(columns=HISTORY_COLS)
  try:
    res = requests.get(
        GAS_WEBAPP_URL,
        params={"action": "get_history", "user_id": anon_id},
        timeout=15,
    )
    rows = res.json()
    if not isinstance(rows, list) or len(rows) <= 1:
      return pd.DataFrame(columns=HISTORY_COLS)
    df_h = pd.DataFrame(rows[1:], columns=rows[0])
    for col in HISTORY_COLS:
      if col not in df_h.columns:
        df_h[col] = np.nan
    df_h = df_h[HISTORY_COLS].copy()
    df_h["date"] = df_h["date"].astype(str).str.slice(0, 10)
    for col in HISTORY_COLS[1:]:
      df_h[col] = pd.to_numeric(df_h[col], errors="coerce")
    df_h = df_h[df_h["date"].str.len() == 10]
    df_h = df_h.sort_values("date").drop_duplicates(
        subset=["date"], keep="last"
    )
    return df_h.reset_index(drop=True)
  except Exception:
    return pd.DataFrame(columns=HISTORY_COLS)


def save_predictions_to_gas(anon_id: str, predictions_list: list):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas"
  try:
    payload = {
        "action": "save_predictions",
        "user_id": anon_id,
        "predictions": predictions_list,
    }
    res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=15)
    return res.json().get("status", "error")
  except Exception:
    return "error"


def save_actual_to_gas(
    anon_id: str, date_str: str, actual_mood: float, fallback_preds: dict
):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas", "GAS_WEBAPP_URL が未設定です。"
  try:
    payload = {
        "action": "save_actual",
        "user_id": anon_id,
        "date": date_str,
        "actual_mood": actual_mood,
        "fallback_preds": fallback_preds,
    }
    res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=15)
    data = res.json()
    return data.get("status", "error"), str(data)
  except Exception as e:
    return "error", str(e)


def render_baseline_inputs(prefix: str, initial_values: dict):
  """初期設定（マイベースライン）の入力フォーム部品を描画して辞書を返す"""
  b1, b2 = st.columns(2)
  with b1:
    b_health = st.slider(
        "平常時の体調スコア (0〜10)",
        0,
        10,
        int(initial_values.get("health_score", 7)),
        key=f"{prefix}_health",
    )
    b_sleep = st.number_input(
        "普段の平均睡眠時間 (時間)",
        0.0,
        14.0,
        float(initial_values.get("sleep_hours", 6.5)),
        step=0.5,
        key=f"{prefix}_sleep",
    )
    b_meal = st.slider(
        "1日の平均食事回数",
        0,
        5,
        int(initial_values.get("meal_count", 3)),
        key=f"{prefix}_meal",
    )
    b_exercise = st.slider(
        "普段の運動スコア (0〜10)",
        0,
        10,
        int(initial_values.get("exercise_score", 3)),
        key=f"{prefix}_exercise",
    )
  with b2:
    b_class = st.slider(
        "1日の平均授業コマ数",
        0,
        6,
        int(initial_values.get("class_count", 2)),
        key=f"{prefix}_class",
    )
    b_work = st.number_input(
        "1日の平均バイト時間 (時間)",
        0.0,
        12.0,
        float(initial_values.get("work_hours", 0.0)),
        step=0.5,
        key=f"{prefix}_work",
    )
    b_has_task = st.checkbox(
        "普段から課題・仕事がある状態が多い",
        value=bool(initial_values.get("has_task", 1)),
        key=f"{prefix}_has_task",
    )
    b_task_rate = st.slider(
        "普段の課題未達成度 (1:残り僅か 〜 10:未着手)",
        1,
        10,
        int(initial_values.get("task_unaccomplished_rate", 5)),
        key=f"{prefix}_task_rate",
    )
    b_deadline = st.number_input(
        "普段の課題締め切りまでの平均日数 (日)",
        1,
        30,
        int(
            initial_values.get("task_deadline_days", 5)
            if initial_values.get("task_deadline_days", 5) < 900
            else 5
        ),
        key=f"{prefix}_deadline",
    )

  return {
      "health_score": b_health,
      "sleep_hours": b_sleep,
      "meal_count": b_meal,
      "exercise_score": b_exercise,
      "class_count": b_class,
      "work_hours": b_work,
      "has_task": 1 if b_has_task else 0,
      "task_unaccomplished_rate": b_task_rate if b_has_task else 0,
      "task_deadline_days": b_deadline if b_has_task else 999,
  }


# ==============================================================================
# ログイン・新規登録画面（登録時に初期設定も入力）
# ==============================================================================
if "anon_id" not in st.session_state:
  st.session_state["anon_id"] = None
if "baseline" not in st.session_state:
  st.session_state["baseline"] = DEFAULT_BASELINE.copy()

if st.session_state["anon_id"] is None:
  st.title("🧠 大学生向け メンタル不調・気分予報 AI")
  st.info(
      "🔒 メールアドレスとパスワードは暗号化（ハッシュ化）され、匿名IDとして管理されます。"
  )

  col_l, col_c, col_r = st.columns([1, 2.4, 1])
  with col_c:
    tab_login, tab_reg = st.tabs(
        ["🔑 ログイン", "📝 新規アカウント登録（初期設定）"]
    )

    with tab_login:
      login_email = st.text_input("メールアドレス", key="login_email")
      login_pass = st.text_input(
          "パスワード", type="password", key="login_pass"
      )
      if st.button("ログインする", use_container_width=True, type="primary"):
        if not login_email or not login_pass:
          st.error("メールアドレスとパスワードを入力してください。")
        elif not GAS_WEBAPP_URL.startswith("http"):
          st.session_state["anon_id"] = make_anon_id(login_email)
          st.session_state["baseline"] = DEFAULT_BASELINE.copy()
          st.rerun()
        else:
          with st.spinner("認証情報と初期設定を読み込み中..."):
            users_dict = fetch_users_from_gas()
            aid = make_anon_id(login_email)
            phash = make_pass_hash(login_pass)
            if aid in users_dict and users_dict[aid]["pass_hash"] == phash:
              st.session_state["anon_id"] = aid
              st.session_state["baseline"] = users_dict[aid]["baseline"]
              st.session_state.pop("last_synced_preds_sig", None)
              st.rerun()
            else:
              st.error("メールアドレスまたはパスワードが正しくありません。")

    with tab_reg:
      reg_email = st.text_input("メールアドレス", key="reg_email")
      reg_pass = st.text_input(
          "パスワード（6文字以上推奨）", type="password", key="reg_pass"
      )
      reg_pass2 = st.text_input(
          "パスワード（確認用）", type="password", key="reg_pass2"
      )

      st.divider()
      st.markdown("#### 📋 初期設定（あなたの普段の生活ベースライン）")
      st.caption(
          "ここで設定した「普段の生活リズム」を基準にして、今後1週間の天気予報と合わせた気分スコアを予測します（ログイン後もいつでも変更できます）。"
      )
      reg_baseline = render_baseline_inputs("reg", DEFAULT_BASELINE)

      if st.button(
          "この初期設定で新規登録して始める",
          use_container_width=True,
          type="primary",
      ):
        if not reg_email or not reg_pass:
          st.error("メールアドレスとパスワードを入力してください。")
        elif reg_pass != reg_pass2:
          st.error("確認用パスワードが一致しません。")
        elif not GAS_WEBAPP_URL.startswith("http"):
          st.error("GAS_WEBAPP_URL が設定されていないため登録できません。")
        else:
          with st.spinner("匿名IDと初期設定を登録中..."):
            aid = make_anon_id(reg_email)
            phash = make_pass_hash(reg_pass)
            status = register_user_to_gas(aid, phash, reg_baseline)
            if status == "ok":
              st.success("✅ 登録が完了しました！")
              st.session_state["anon_id"] = aid
              st.session_state["baseline"] = reg_baseline
              st.session_state.pop("last_synced_preds_sig", None)
              st.rerun()
            elif status == "exists":
              st.warning(
                  "このメールアドレスはすでに登録されています。「ログイン」タブからログインしてください。"
              )
            else:
              st.error("登録に失敗しました。GASの設定を確認してください。")

  st.stop()


# ==============================================================================
# データ前処理＆パーソナライズ学習関数
# ==============================================================================
def rename_columns_safely(df_in):
  new_cols = {}
  for col in df_in.columns:
    c_str = str(col)
    if "タイムスタンプ" in c_str or "timestamp" in c_str.lower():
      new_cols[col] = "timestamp"
    elif "メールアドレス" in c_str or "user_id" in c_str.lower():
      new_cols[col] = "user_id"
    elif "食事" in c_str or "meal" in c_str.lower():
      new_cols[col] = "meal_count"
    elif "睡眠" in c_str or "sleep" in c_str.lower():
      new_cols[col] = "sleep_hours"
    elif "体調" in c_str or "health" in c_str.lower():
      new_cols[col] = "health_score"
    elif "気分" in c_str or "mood" in c_str.lower():
      new_cols[col] = "mood_score"
    elif "運動" in c_str or "exercise" in c_str.lower():
      new_cols[col] = "exercise_score"
    elif "授業" in c_str or "コマ" in c_str or "class" in c_str.lower():
      new_cols[col] = "class_count"
    elif "バイト" in c_str or "実働" in c_str or "work" in c_str.lower():
      new_cols[col] = "work_hours"
    elif "ありますか" in c_str or "has_task" in c_str.lower():
      new_cols[col] = "has_task"
    elif "達成" in c_str or "残量" in c_str or "unaccomplished" in c_str.lower():
      new_cols[col] = "task_unaccomplished_rate"
    elif "締め切り" in c_str or "締切" in c_str or "deadline" in c_str.lower():
      new_cols[col] = "task_deadline_days"
  return df_in.rename(columns=new_cols)


@st.cache_data(ttl=600)
def load_and_train(current_anon_id: str):
  df_raw = None
  if GAS_WEBAPP_URL.startswith("http"):
    try:
      res = requests.get(
          GAS_WEBAPP_URL, params={"action": "get_records"}, timeout=15
      )
      rows = res.json()
      if isinstance(rows, list) and len(rows) > 1:
        df_raw = pd.DataFrame(rows[1:], columns=rows[0])
    except Exception:
      pass

  if df_raw is None:
    try:
      df_raw = pd.read_csv(SPREADSHEET_URL)
    except Exception:
      st.error("学習データの取得に失敗しました。")
      return None, None, None, 0

  df = rename_columns_safely(df_raw).copy()

  if "timestamp" in df.columns:
    df["datetime"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    df["date"] = df["datetime"].dt.strftime("%Y-%m-%d")
  else:
    return None, None, None, 0

  df["user_id"] = (
      df["user_id"].fillna("user_unknown").astype(str)
      if "user_id" in df.columns
      else "user_default"
  )
  df = df.sort_values("datetime").drop_duplicates(
      subset=["user_id", "date"], keep="last"
  )

  numeric_cols = [
      "meal_count",
      "sleep_hours",
      "health_score",
      "mood_score",
      "exercise_score",
      "class_count",
      "work_hours",
      "task_unaccomplished_rate",
      "task_deadline_days",
  ]
  for col in numeric_cols:
    if col in df.columns:
      df[col] = pd.to_numeric(
          df[col].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce"
      ).fillna(0)
    else:
      df[col] = 0.0

  if "has_task" in df.columns:
    df["has_task"] = (
        df["has_task"]
        .astype(str)
        .apply(lambda x: 1 if ("はい" in x or x.strip() == "1") else 0)
    )
  else:
    df["has_task"] = 0

  df["task_deadline_days"] = df["task_deadline_days"].replace(0, 999)
  df = df.fillna(0)

  today_str = datetime.datetime.now(JST).strftime("%Y-%m-%d")
  start_date = df["date"].min()
  end_date = min(df["date"].max(), today_str)

  weather_url = (
      f"https://archive-api.open-meteo.com/v1/archive?"
      f"latitude=35.6895&longitude=139.6917&"
      f"start_date={start_date}&end_date={end_date}&"
      f"daily=surface_pressure_mean,temperature_2m_max,relative_humidity_2m_mean&"
      f"timezone=Asia%2FTokyo"
  )

  try:
    res = requests.get(weather_url, timeout=20).json()
    df_weather = pd.DataFrame({
        "date": res["daily"]["time"],
        "pressure": res["daily"]["surface_pressure_mean"],
        "max_temp": res["daily"]["temperature_2m_max"],
        "humidity": res["daily"]["relative_humidity_2m_mean"],
    })
    df_weather["pressure_diff"] = (
        df_weather["pressure"].diff().fillna(0).round(1)
    )
    df = pd.merge(df, df_weather, on="date", how="left").fillna(0)
  except Exception:
    for w_col in ["pressure", "pressure_diff", "max_temp", "humidity"]:
      if w_col not in df.columns:
        df[w_col] = 0.0

  generic_features = [
      "health_score",
      "sleep_hours",
      "meal_count",
      "exercise_score",
      "class_count",
      "work_hours",
      "has_task",
      "task_unaccomplished_rate",
      "task_deadline_days",
      "pressure",
      "pressure_diff",
      "max_temp",
      "humidity",
  ]
  valid_features = [f for f in generic_features if f in df.columns]

  X = df[valid_features]
  y = df["mood_score"]

  my_record_count = int((df["user_id"] == current_anon_id).sum())
  sample_weights = np.where(df["user_id"] == current_anon_id, 5.0, 1.0)

  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X)

  lgb_model = lgb.LGBMRegressor(
      n_estimators=100,
      learning_rate=0.05,
      max_depth=3,
      min_child_samples=1,
      random_state=42,
      verbose=-1,
  )
  lgb_model.fit(X, y, sample_weight=sample_weights)

  lasso_model = Lasso(alpha=0.1, random_state=42)
  lasso_model.fit(X_scaled, y, sample_weight=sample_weights)

  ridge_model = Ridge(alpha=1.0, random_state=42)
  ridge_model.fit(X_scaled, y, sample_weight=sample_weights)

  bayes_model = BayesianRidge()
  bayes_model.fit(X_scaled, y, sample_weight=sample_weights)

  models = {
      "LightGBM": (lgb_model, False),
      "ラッソ回帰 (Lasso)": (lasso_model, True),
      "リッジ回帰 (Ridge)": (ridge_model, True),
      "ベイズ線形回帰 (BayesianRidge)": (bayes_model, True),
  }

  return models, scaler, valid_features, my_record_count


# ==============================================================================
# 天気予報取得（昨日分も含めて取得し、当日の前日気圧差も正確に算出）
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner="天気予報データを取得中...")
def _fetch_weather_forecast_cached(cache_date_key: str):
  forecast_url = (
      "https://api.open-meteo.com/v1/forecast?"
      "latitude=35.6895&longitude=139.6917&"
      "daily=surface_pressure_mean,temperature_2m_max,relative_humidity_2m_mean&"
      "timezone=Asia%2FTokyo&past_days=1&forecast_days=8"
  )
  last_err = None
  for _ in range(3):
    try:
      res = requests.get(forecast_url, timeout=25)
      res.raise_for_status()
      data = res.json()
      df_f = pd.DataFrame({
          "date": data["daily"]["time"],
          "pressure": data["daily"]["surface_pressure_mean"],
          "max_temp": data["daily"]["temperature_2m_max"],
          "humidity": data["daily"]["relative_humidity_2m_mean"],
      })
      df_f["pressure_diff"] = df_f["pressure"].diff().fillna(0).round(1)
      return df_f
    except Exception as e:
      last_err = e
      time.sleep(2)
  raise last_err


def get_weather_forecast(today_jst: datetime.date):
  try:
    return _fetch_weather_forecast_cached(today_jst.strftime("%Y-%m-%d"))
  except Exception:
    st.warning(
        "⚠️ 天気予報APIの応答が混み合っているため、標準的な気象データ（1013 hPa）で予測を表示しています。"
    )
    dates = [
        (today_jst + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(-1, 8)
    ]
    return pd.DataFrame({
        "date": dates,
        "pressure": [1013.0] * 9,
        "pressure_diff": [0.0] * 9,
        "max_temp": [20.0] * 9,
        "humidity": [50.0] * 9,
    })


def predict_for_day(
    models, scaler, valid_features, baseline_dict, weather_row, day_offset
):
  base_deadline = int(baseline_dict.get("task_deadline_days", 5))
  day_deadline = (
      max(1, base_deadline - max(0, day_offset - 1))
      if baseline_dict.get("has_task", 1) == 1
      else 999
  )
  input_data = {
      "health_score": baseline_dict["health_score"],
      "sleep_hours": baseline_dict["sleep_hours"],
      "meal_count": baseline_dict["meal_count"],
      "exercise_score": baseline_dict["exercise_score"],
      "class_count": baseline_dict["class_count"],
      "work_hours": baseline_dict["work_hours"],
      "has_task": baseline_dict["has_task"],
      "task_unaccomplished_rate": baseline_dict["task_unaccomplished_rate"],
      "task_deadline_days": day_deadline,
      "pressure": float(weather_row["pressure"]),
      "pressure_diff": float(weather_row["pressure_diff"]),
      "max_temp": float(weather_row["max_temp"]),
      "humidity": float(weather_row["humidity"]),
  }
  input_df = pd.DataFrame([input_data])[valid_features]
  input_scaled = scaler.transform(input_df)

  preds = {}
  for name, (m, need_scale) in models.items():
    X_in = input_scaled if need_scale else input_df
    pred_val = np.clip(m.predict(X_in)[0], 0, 10)
    preds[name] = round(float(pred_val), 1)
  return preds


# ==============================================================================
# メイン初期化
# ==============================================================================
current_user = st.session_state["anon_id"]
user_baseline = st.session_state["baseline"]
today_jst = datetime.datetime.now(JST).date()
today_str = today_jst.strftime("%Y-%m-%d")

models, scaler, valid_features, my_record_count = load_and_train(current_user)

# ==============================================================================
# ヘッダー＆ページ切り替えUI
# ==============================================================================
top_col1, top_col2 = st.columns([4, 1])
with top_col1:
  st.title("🧠 メンタル不調・気分予報 AI（パーソナル比較版）")
  st.caption(
      f"ログインID: `{current_user}` ｜ あなたの蓄積データ数: **{my_record_count} 件**（あなたの記録を5倍重視してAIが学習中）"
  )
with top_col2:
  st.write("")
  if st.button("ログアウト", use_container_width=True):
    st.session_state["anon_id"] = None
    st.session_state["baseline"] = DEFAULT_BASELINE.copy()
    st.session_state.pop("last_synced_preds_sig", None)
    st.rerun()

page_mode = st.radio(
    "表示する画面を選択してください：",
    [
        "📊 今後1週間の気分予報＆過去1週間比較",
        "📝 今日のアンケート（体調・気分）を記録",
        "⚙️ 初期設定（マイベースライン変更）",
    ],
    horizontal=True,
)
st.divider()

# ==============================================================================
# サイドバー（今後1週間予報のモデル選択と初期設定サマリー）
# ==============================================================================
st.sidebar.header("🤖 今後1週間予報のモデル選択")
selected_models = st.sidebar.multiselect(
    "今後1週間の予測グラフに比較表示するモデルを選択",
    options=MODEL_NAMES if models else [],
    default=MODEL_NAMES if models else [],
)

st.sidebar.divider()
st.sidebar.header("📌 現在の初期設定（基準値）")
st.sidebar.markdown(
    f"""
- **平常時の体調**: {user_baseline['health_score']} / 10
- **平均睡眠時間**: {user_baseline['sleep_hours']} 時間
- **1日の食事回数**: {user_baseline['meal_count']} 回
- **運動スコア**: {user_baseline['exercise_score']} / 10
- **平均授業コマ数**: {user_baseline['class_count']} コマ
- **平均バイト時間**: {user_baseline['work_hours']} 時間
- **課題・仕事**: {'あり（未達成度 ' + str(user_baseline['task_unaccomplished_rate']) + '）' if user_baseline['has_task'] else 'なし'}
"""
)
st.sidebar.caption(
    "※基準値を変更したい場合は上の「⚙️ 初期設定」からいつでも更新できます。"
)


# ==============================================================================
# 画面1：1週間予報 ＋ 過去1週間の予測 vs 実績比較
# ==============================================================================
if page_mode == "📊 今後1週間の気分予報＆過去1週間比較":
  if models is not None:
    if not selected_models:
      st.warning("⚠️ サイドバーから少なくとも1つのモデルを選択してください。")
      st.stop()

    active_baseline = user_baseline.copy()
    with st.expander(
        "🔧 来週だけ予定が変わる場合の一時シミュレーション（初期設定や保存済み予測は変更されません）",
        expanded=False,
    ):
      use_temp_sim = st.checkbox(
          "一時的な予定変更をグラフに反映する", value=False
      )
      if use_temp_sim:
        active_baseline = render_baseline_inputs("sim", user_baseline)

    df_forecast = get_weather_forecast(today_jst)
    df_today_w = df_forecast[df_forecast["date"] == today_str]
    df_future_w = (
        df_forecast[df_forecast["date"] > today_str]
        .head(7)
        .reset_index(drop=True)
    )

    weekly_results = []
    history_sync_payload = []

    if not use_temp_sim and not df_today_w.empty:
      t_preds = predict_for_day(
          models,
          scaler,
          valid_features,
          user_baseline,
          df_today_w.iloc[0],
          day_offset=0,
      )
      history_sync_payload.append({
          "date": today_str,
          "pred_LightGBM": t_preds["LightGBM"],
          "pred_Lasso": t_preds["ラッソ回帰 (Lasso)"],
          "pred_Ridge": t_preds["リッジ回帰 (Ridge)"],
          "pred_BayesianRidge": t_preds["ベイズ線形回帰 (BayesianRidge)"],
      })

    def get_status_and_advice(score):
      if score < 4.0:
        return (
            "⚠️ 不調注意",
            "気圧変動や生活負荷により気分が沈みやすい日です。無理せず休息を優先してください。",
        )
      elif score < 6.0:
        return (
            "🟡 通常",
            "平常運転のコンディションです。マイペースに過ごしましょう。",
        )
      else:
        return (
            "🟢 好調",
            "非常に良好なコンディションの予測です！集中したいタスクを進めましょう。",
        )

    for idx, w_row in df_future_w.iterrows():
      day_offset = idx + 1
      target_date = w_row["date"]
      day_preds = predict_for_day(
          models,
          scaler,
          valid_features,
          active_baseline,
          w_row,
          day_offset=day_offset,
      )

      if not use_temp_sim:
        history_sync_payload.append({
            "date": target_date,
            "pred_LightGBM": day_preds["LightGBM"],
            "pred_Lasso": day_preds["ラッソ回帰 (Lasso)"],
            "pred_Ridge": day_preds["リッジ回帰 (Ridge)"],
            "pred_BayesianRidge": day_preds["ベイズ線形回帰 (BayesianRidge)"],
        })

      primary_score = day_preds[selected_models[0]]
      status, advice = get_status_and_advice(primary_score)

      row_dict = {
          "日付": target_date,
          "気圧(hPa)": round(float(w_row["pressure"]), 1),
          "前日気圧差(hPa)": round(float(w_row["pressure_diff"]), 1),
          "最高気温(℃)": round(float(w_row["max_temp"]), 1),
          "湿度(%)": round(float(w_row["humidity"]), 1),
          "判定": status,
          "アドバイス": advice,
      }
      for name in MODEL_NAMES:
        row_dict[name] = day_preds[name]
      weekly_results.append(row_dict)

    if not use_temp_sim and history_sync_payload:
      sync_sig = (
          current_user,
          today_str,
          json.dumps(history_sync_payload, sort_keys=True),
      )
      if st.session_state.get("last_synced_preds_sig") != sync_sig:
        save_status = save_predictions_to_gas(
            current_user, history_sync_payload
        )
        if save_status == "ok":
          st.session_state["last_synced_preds_sig"] = sync_sig
          fetch_history_from_gas.clear()

    df_res = pd.DataFrame(weekly_results)
    primary_model = selected_models[0]

    # サマリー指標（明日）
    tomorrow_score = df_res.loc[0, primary_model]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"明日の予測 ({primary_model})", f"{tomorrow_score} / 10.0")
    col2.metric(
        "明日の前日気圧差(ΔP)", f"{df_res.loc[0, '前日気圧差(hPa)']} hPa"
    )
    col3.metric("明日の予測湿度", f"{df_res.loc[0, '湿度(%)']} %")
    col4.metric("明日のコンディション", df_res.loc[0, "判定"])

    st.divider()

    # ==========================================================================
    # ① 今後1週間の気分スコア & 気圧変化(ΔP) 推移グラフ
    # ==========================================================================
    st.subheader("📈 今後1週間の気分スコア & 気圧変化(ΔP) 推移")

    zoom_y = st.checkbox(
        "🔍 縦軸（気分スコア）を拡大してモデル間の差を強調する",
        value=True,
        key="zoom_future_y",
    )

    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    ax2 = ax1.twinx()

    for name in selected_models:
      style = MODEL_STYLES.get(name, {"marker": "o"})
      ax1.plot(
          df_res["日付"],
          df_res[name],
          label=name,
          linewidth=2.5,
          **style,
      )

    ax1.set_ylabel("気分スコア", color="#1f77b4", fontsize=12)
    if zoom_y:
      y_min = df_res[selected_models].min().min()
      y_max = df_res[selected_models].max().max()
      margin = max(0.3, (y_max - y_min) * 0.3)
      ax1.set_ylim(max(0, y_min - margin), min(10.2, y_max + margin))
    else:
      ax1.set_ylim(-0.5, 10.5)

    ax1.grid(True, linestyle="--", alpha=0.5)

    colors = [
        "#ff7f0e" if x < -3 else "#2ca02c" for x in df_res["前日気圧差(hPa)"]
    ]
    ax2.bar(
        df_res["日付"],
        df_res["前日気圧差(hPa)"],
        alpha=0.18,
        color=colors,
        label="前日気圧差 ΔP (hPa)",
    )
    ax2.set_ylabel("前日気圧差 ΔP (hPa)", color="#2ca02c", fontsize=12)
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    ax1.set_title("1週間のメンタルバイオリズム予報（モデル比較）", fontsize=14, pad=14)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=min(3, len(labels1) + len(labels2)),
        frameon=True,
        facecolor="white",
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # ==========================================================================
    # ② 過去1週間の予測 vs 実績（正解データ）推移グラフ
    #    ・モデル別選択（1モデル単体比較〜全モデル比較まで自由に変更可）
    #    ・縦軸拡大チェックボックス付き
    #    ・凡例をグラフ下側配置にしてタイトルとの重なりを完全解消
    # ==========================================================================
    st.subheader("📊 過去1週間の予測 vs 実績（正解データ）推移")

    past_selected_models = st.multiselect(
        "正解データと比較するモデルを選択（1つだけ選ぶと「特定モデル vs 正解データ」の単体比較ができます）",
        options=MODEL_NAMES,
        default=MODEL_NAMES,
        key="past_selected_models",
    )

    zoom_past_y = st.checkbox(
        "🔍 縦軸（気分スコア）を拡大してモデル間の差を強調する",
        value=True,
        key="zoom_past_y",
    )

    df_history = fetch_history_from_gas(current_user)
    df_past_week = (
        df_history[
            (df_history["date"] <= today_str)
            & (df_history["actual_mood"].notna())
        ]
        .tail(7)
        .copy()
    )

    if df_past_week.empty:
      st.info(
          "まだ正解データが記録されていません。画面上部の「📝 今日のアンケート（体調・気分）を記録」から気分スコアを送信すると、1日目の点からグラフと精度評価が自動で蓄積・更新されます。"
      )
    else:
      fig_past, ax_past = plt.subplots(figsize=(10, 4.8))

      # 正解データ（実際の気分スコア）は常に表示
      ax_past.plot(
          df_past_week["date"],
          df_past_week["actual_mood"],
          marker="o",
          color="#e377c2",
          linewidth=3.0,
          markersize=9,
          zorder=10,
          label="実際の気分スコア（正解データ）",
      )

      # 選択されたモデルだけを重ね描き
      for idx_m, m_name in enumerate(past_selected_models):
        p_col = MODEL_PRED_COL[m_name]
        style = MODEL_STYLES[m_name].copy()
        ax_past.plot(
            df_past_week["date"],
            df_past_week[p_col],
            linewidth=2.2,
            alpha=0.9,
            zorder=5 + idx_m,
            label=f"{m_name} 予測",
            **style,
        )

      ax_past.set_ylabel("気分スコア (0〜10)", fontsize=12)

      # 縦軸の拡大・全体切り替え
      if zoom_past_y:
        ylim_cols = ["actual_mood"] + [
            MODEL_PRED_COL[m] for m in past_selected_models
        ]
        vals = df_past_week[ylim_cols].to_numpy(dtype=float).flatten()
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0:
          y_min = float(np.min(vals))
          y_max = float(np.max(vals))
          margin = max(0.3, (y_max - y_min) * 0.3)
          ax_past.set_ylim(max(0.0, y_min - margin), min(10.2, y_max + margin))
        else:
          ax_past.set_ylim(-0.5, 10.5)
      else:
        ax_past.set_ylim(-0.5, 10.5)

      ax_past.grid(True, linestyle="--", alpha=0.5)
      ax_past.set_title(
          "過去1週間の予測精度トラッキング（正解データ比較）",
          fontsize=14,
          pad=14,
      )

      # タイトルと絶対に被らないよう、凡例はグラフ下側の枠外に配置
      total_legend_items = 1 + len(past_selected_models)
      ax_past.legend(
          loc="upper center",
          bbox_to_anchor=(0.5, -0.15),
          ncol=min(3, total_legend_items),
          frameon=True,
          facecolor="white",
      )

      fig_past.tight_layout()
      st.pyplot(fig_past)
      plt.close(fig_past)

      if not past_selected_models:
        st.caption(
            "※ 現在は「実際の気分スコア（正解データ）」のみ表示しています。上の選択欄から比較したいモデルを追加してください。"
        )

    # ==========================================================================
    # ③ 過去1週間のモデル別 予測精度評価表 ＋ 評価方法ごとの比較グラフ
    # ==========================================================================
    st.subheader("🏆 モデル別 予測精度評価表（過去1週間：MAE / RMSE / SMAPE）")
    st.caption(
        "※ いずれの指標も数値が「0」に近いほど予測精度が高いことを示します（事前に予測が保存されていた日のみ集計）。"
    )

    eval_rows = []
    for name in MODEL_NAMES:
      p_col = MODEL_PRED_COL[name]
      if not df_past_week.empty:
        valid_pair = df_past_week[["actual_mood", p_col]].dropna()
      else:
        valid_pair = pd.DataFrame()

      if len(valid_pair) > 0:
        mae_val, rmse_val, smape_val = calc_metrics(
            valid_pair["actual_mood"], valid_pair[p_col]
        )
        eval_rows.append({
            "モデル名": name,
            "評価日数 (日)": len(valid_pair),
            "MAE (平均絶対誤差)": mae_val,
            "RMSE (二乗平均平方根誤差)": rmse_val,
            "SMAPE (対称平均絶対パーセント誤差 %)": smape_val,
        })
      else:
        eval_rows.append({
            "モデル名": name,
            "評価日数 (日)": 0,
            "MAE (平均絶対誤差)": None,
            "RMSE (二乗平均平方根誤差)": None,
            "SMAPE (対称平均絶対パーセント誤差 %)": None,
        })

    df_eval = pd.DataFrame(eval_rows)
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    # 評価方法ごと（MAE / RMSE / SMAPE）のモデル比較グラフ
    has_eval_data = (
        not df_eval.empty
        and df_eval["MAE (平均絶対誤差)"].notna().any()
    )
    if has_eval_data:
      st.markdown("##### 📊 評価方法別 モデル精度比較グラフ（棒が低いほど高精度）")
      metric_configs = [
          (
              "MAE (平均絶対誤差)",
              "MAE（平均絶対誤差）",
              "誤差（スコア）",
              "{:.3f}",
          ),
          (
              "RMSE (二乗平均平方根誤差)",
              "RMSE（二乗平均平方根誤差）",
              "誤差（スコア）",
              "{:.3f}",
          ),
          (
              "SMAPE (対称平均絶対パーセント誤差 %)",
              "SMAPE（対称平均絶対パーセント誤差）",
              "誤差率 (%)",
              "{:.2f}%",
          ),
      ]

      fig_eval, axes_eval = plt.subplots(1, 3, figsize=(13, 4.2))
      short_labels = [MODEL_SHORT_NAMES[m] for m in df_eval["モデル名"]]
      bar_colors = [MODEL_STYLES[m]["color"] for m in df_eval["モデル名"]]

      for ax_e, (col_name, title_txt, ylabel_txt, fmt_str) in zip(
          axes_eval, metric_configs
      ):
        vals = df_eval[col_name].fillna(0.0).to_numpy(dtype=float)
        bars = ax_e.bar(
            short_labels,
            vals,
            color=bar_colors,
            alpha=0.85,
            width=0.58,
            edgecolor="#333333",
            linewidth=0.7,
        )
        max_v = float(np.max(vals)) if len(vals) > 0 else 1.0
        upper_lim = max_v * 1.25 if max_v > 0 else 1.0
        ax_e.set_ylim(0, upper_lim)
        ax_e.set_title(title_txt, fontsize=11.5, pad=10)
        ax_e.set_ylabel(ylabel_txt, fontsize=10)
        ax_e.grid(axis="y", linestyle="--", alpha=0.5)
        ax_e.tick_params(axis="x", labelsize=9.5)

        for bar, val in zip(bars, vals):
          ax_e.text(
              bar.get_x() + bar.get_width() / 2.0,
              val + upper_lim * 0.03,
              fmt_str.format(val),
              ha="center",
              va="bottom",
              fontsize=9.5,
              fontweight="bold",
          )

      fig_eval.tight_layout()
      st.pyplot(fig_eval)
      plt.close(fig_eval)

    if not df_past_week.empty:
      with st.expander("📋 過去1週間の日別 実績・予測スコア一覧を見る"):
        display_past = df_past_week.rename(
            columns={
                "date": "日付",
                "actual_mood": "実際の気分（正解）",
                "pred_LightGBM": "LightGBM 予測",
                "pred_Lasso": "ラッソ回帰 予測",
                "pred_Ridge": "リッジ回帰 予測",
                "pred_BayesianRidge": "ベイズ線形回帰 予測",
            }
        )
        st.dataframe(display_past, use_container_width=True, hide_index=True)

    st.divider()

    # ==========================================================================
    # ④ 今後1週間のモデル別 予測気分スコア比較表
    # ==========================================================================
    st.subheader("📊 モデル別 予測気分スコア比較表（今後1週間）")
    display_cols = [
        "日付",
        "前日気圧差(hPa)",
        "最高気温(℃)",
        "湿度(%)",
    ] + selected_models
    st.dataframe(
        df_res[display_cols], use_container_width=True, hide_index=True
    )

    st.divider()

    # ==========================================================================
    # ⑤ 日別詳細アドバイス一覧
    # ==========================================================================
    st.subheader("📅 日別アドバイス一覧")
    for _, row in df_res.iterrows():
      with st.expander(
          f"📅 {row['日付']} | {primary_model}予測: {row[primary_model]} ({row['判定']})"
      ):
        st.write(
            f"・**気象条件**: 気圧 {row['気圧(hPa)']} hPa (前日比:"
            f" {row['前日気圧差(hPa)']} hPa) / 最高気温 {row['最高気温(℃)']} ℃"
            f" / 湿度 {row['湿度(%)']} %"
        )
        st.write(f"・**アドバイス**: {row['アドバイス']}")


# ==============================================================================
# 画面2：今日のアンケート記録フォーム（AI再学習 ＋ 過去比較用正解データを同時保存）
# ==============================================================================
elif page_mode == "📝 今日のアンケート（体調・気分）を記録":
  st.subheader("📝 今日の実際の体調・気分アンケート（正解データ記録）")
  st.info(
      "入力した内容はスプレッドシートへ保存され、①AIモデルの即座の再学習、②「過去1週間の予測 vs 実績」グラフおよび精度評価の更新に自動で反映されます。"
  )

  with st.form("daily_record_form"):
    rec_date = st.date_input(
        "記録日（過去日の入力も可能・未来日は選択不可）",
        value=today_jst,
        max_value=today_jst,
    )
    st.divider()

    r_col1, r_col2 = st.columns(2)
    with r_col1:
      rec_mood = st.slider(
          "★ 今日の【実際の気分スコア（正解データ）】 (0:最悪 〜 10:最高)",
          0.0,
          10.0,
          7.0,
          step=0.5,
      )
      rec_health = st.slider(
          "今日の体調スコア (0:絶不調 〜 10:絶好調)",
          0,
          10,
          int(user_baseline["health_score"]),
      )
      rec_sleep = st.number_input(
          "昨晩の睡眠時間 (時間)",
          0.0,
          15.0,
          float(user_baseline["sleep_hours"]),
          step=0.5,
      )
      rec_meal = st.slider(
          "今日の食事回数", 0, 5, int(user_baseline["meal_count"])
      )
      rec_exercise = st.slider(
          "今日の運動スコア (0:無 〜 10:激しい)",
          0,
          10,
          int(user_baseline["exercise_score"]),
      )

    with r_col2:
      rec_class = st.slider(
          "今日の授業コマ数", 0, 6, int(user_baseline["class_count"])
      )
      rec_work = st.number_input(
          "今日のアルバイト時間 (時間)",
          0.0,
          12.0,
          float(user_baseline["work_hours"]),
          step=0.5,
      )
      rec_has_task = st.checkbox(
          "残っている課題・仕事がある", value=bool(user_baseline["has_task"])
      )
      rec_task_rate = st.slider(
          "課題の未達成度 (1:残り僅か 〜 10:未着手)",
          1,
          10,
          int(user_baseline["task_unaccomplished_rate"]),
      )
      rec_deadline = st.number_input(
          "直近の締め切りは何日後？ (課題なしは999)",
          0,
          999,
          int(user_baseline["task_deadline_days"]),
      )

    submitted = st.form_submit_button(
        "💾 記録を保存してAIを再学習＆過去グラフを更新する",
        type="primary",
        use_container_width=True,
    )

    if submitted:
      with st.spinner(
          "スプレッドシートへ保存・正解データ登録・AI再学習を実行中..."
      ):
        now_time_str = datetime.datetime.now(JST).strftime("%H:%M:%S")
        rec_date_str = rec_date.strftime("%Y-%m-%d")
        rec_ts = f"{rec_date.strftime('%Y/%m/%d')} {now_time_str}"

        record_payload = {
            "timestamp": rec_ts,
            "user_id": current_user,
            "meal_count": rec_meal,
            "sleep_hours": rec_sleep,
            "health_score": rec_health,
            "mood_score": rec_mood,
            "exercise_score": rec_exercise,
            "class_count": rec_class,
            "work_hours": rec_work,
            "has_task": 1 if rec_has_task else 0,
            "task_unaccomplished_rate": rec_task_rate if rec_has_task else 0,
            "task_deadline_days": rec_deadline if rec_has_task else 999,
        }
        status_rec, detail_rec = save_record_to_gas(record_payload)

        fallback_preds = {}
        if rec_date == today_jst and models is not None:
          df_f = get_weather_forecast(today_jst)
          df_t = df_f[df_f["date"] == today_str]
          if not df_t.empty:
            t_preds = predict_for_day(
                models,
                scaler,
                valid_features,
                user_baseline,
                df_t.iloc[0],
                day_offset=0,
            )
            fallback_preds = {
                "pred_LightGBM": t_preds["LightGBM"],
                "pred_Lasso": t_preds["ラッソ回帰 (Lasso)"],
                "pred_Ridge": t_preds["リッジ回帰 (Ridge)"],
                "pred_BayesianRidge": t_preds["ベイズ線形回帰 (BayesianRidge)"],
            }

        status_hist, detail_hist = save_actual_to_gas(
            current_user, rec_date_str, float(rec_mood), fallback_preds
        )

        if status_rec == "ok" and status_hist == "ok":
          st.cache_data.clear()
          st.session_state.pop("last_synced_preds_sig", None)
          st.success(
              f"✅ {rec_date_str} のアンケートと正解データ（気分スコア: {rec_mood}）を保存し、AIを再学習しました！「📊 今後1週間の気分予報＆過去1週間比較」に切り替えると更新されたグラフが見られます。"
          )
        else:
          st.error(
              f"❌ 保存処理でエラーが発生しました（記録: {detail_rec} / 履歴: {detail_hist}）。GASが最新バージョンで再デプロイされているか確認してください。"
          )


# ==============================================================================
# 画面3：初期設定（マイベースライン）の変更画面
# ==============================================================================
else:
  st.subheader("⚙️ 初期設定（あなたの普段の生活ベースライン）")
  st.info(
      "時間割の変更やバイトの増減など、普段の生活リズムが変わったときにここで更新すると、以降の1週間予報の基準値に自動反映されます。"
  )

  updated_baseline = render_baseline_inputs("edit", user_baseline)

  if st.button(
      "💾 この初期設定を保存する", type="primary", use_container_width=True
  ):
    with st.spinner("初期設定をスプレッドシートに保存中..."):
      st.session_state["baseline"] = updated_baseline
      status = update_baseline_to_gas(current_user, updated_baseline)
      if status == "ok":
        st.session_state.pop("last_synced_preds_sig", None)
        st.success(
            "✅ 初期設定を保存しました！「📊 今後1週間の気分予報＆過去1週間比較」に切り替えると新しい基準で予測が表示されます。"
        )
      elif status == "no_gas":
        st.warning(
            "⚠️ GASのURLが未設定のため、今回の画面表示にのみ反映しました。"
        )
      else:
        st.error(
            "❌ スプレッドシートへの保存に失敗しました。GASが最新バージョンで再デプロイされているか確認してください。"
        )
