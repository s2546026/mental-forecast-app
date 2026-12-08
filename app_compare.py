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

try:
  import japanize_matplotlib
except ImportError:
  plt.rcParams["font.sans-serif"] = [
      "IPAexGothic",
      "IPAGothic",
      "Noto Sans CJK JP",
      "DejaVu Sans",
  ]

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

st.set_page_config(
    page_title="大学生向け メンタル不調・気分予測AI",
    page_icon="🧠",
    layout="wide",
)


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
  now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
    tab_login, tab_reg = st.tabs(["🔑 ログイン", "📝 新規アカウント登録（初期設定）"])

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
      if len(rows) > 1:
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

  today_str = datetime.date.today().strftime("%Y-%m-%d")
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


current_user = st.session_state["anon_id"]
user_baseline = st.session_state["baseline"]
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
    st.rerun()

page_mode = st.radio(
    "表示する画面を選択してください：",
    [
        "📊 今後1週間の気分予報＆モデル比較",
        "📝 今日のアンケート（体調・気分）を記録",
        "⚙️ 初期設定（マイベースライン変更）",
    ],
    horizontal=True,
)
st.divider()

# ==============================================================================
# サイドバー（モデル選択と現在の初期設定サマリーのみに整理）
# ==============================================================================
st.sidebar.header("🤖 表示モデルの選択")
selected_models = st.sidebar.multiselect(
    "グラフに比較表示するモデルを選択",
    options=list(models.keys()) if models else [],
    default=list(models.keys()) if models else [],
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
# 天気予報取得（タイムアウト対策・自動リトライ付き）
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner="天気予報データを取得中...")
def _fetch_weather_forecast_cached():
  forecast_url = (
      "https://api.open-meteo.com/v1/forecast?"
      "latitude=35.6895&longitude=139.6917&"
      "daily=surface_pressure_mean,temperature_2m_max,relative_humidity_2m_mean&"
      "timezone=Asia%2FTokyo&forecast_days=8"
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


def get_weather_forecast():
  try:
    return _fetch_weather_forecast_cached()
  except Exception:
    st.warning(
        "⚠️ 天気予報APIの応答が混み合っているため、標準的な気象データ（1013 hPa）で予測を表示しています。"
    )
    today = datetime.date.today()
    dates = [
        (today + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(8)
    ]
    return pd.DataFrame({
        "date": dates,
        "pressure": [1013.0] * 8,
        "pressure_diff": [0.0] * 8,
        "max_temp": [20.0] * 8,
        "humidity": [50.0] * 8,
    })


# ==============================================================================
# 画面1：1週間予報＆モデル比較（初期設定ベースライン＋天気予報で自動計算）
# ==============================================================================
if page_mode == "📊 今後1週間の気分予報＆モデル比較":
  if models is not None:
    if not selected_models:
      st.warning("⚠️ サイドバーから少なくとも1つのモデルを選択してください。")
      st.stop()

    # 普段は保存済みの初期設定をそのまま使用。必要なときだけ一時シミュレーション可能
    active_baseline = user_baseline.copy()
    with st.expander(
        "🔧 来週だけ予定が変わる場合の一時シミュレーション（初期設定は変更されません）",
        expanded=False,
    ):
      use_temp_sim = st.checkbox(
          "一時的な予定変更をグラフに反映する", value=False
      )
      if use_temp_sim:
        active_baseline = render_baseline_inputs("sim", user_baseline)

    df_forecast = get_weather_forecast()

    weekly_results = []
    for i in range(1, 8):
      target_date = df_forecast.loc[i, "date"]
      w_pressure = df_forecast.loc[i, "pressure"]
      w_p_diff = df_forecast.loc[i, "pressure_diff"]
      w_temp = df_forecast.loc[i, "max_temp"]
      w_humidity = df_forecast.loc[i, "humidity"]

      base_deadline = int(active_baseline.get("task_deadline_days", 5))
      day_deadline = (
          max(1, base_deadline - (i - 1))
          if active_baseline.get("has_task", 1) == 1
          else 999
      )

      input_data = {
          "health_score": active_baseline["health_score"],
          "sleep_hours": active_baseline["sleep_hours"],
          "meal_count": active_baseline["meal_count"],
          "exercise_score": active_baseline["exercise_score"],
          "class_count": active_baseline["class_count"],
          "work_hours": active_baseline["work_hours"],
          "has_task": active_baseline["has_task"],
          "task_unaccomplished_rate": active_baseline["task_unaccomplished_rate"],
          "task_deadline_days": day_deadline,
          "pressure": w_pressure,
          "pressure_diff": w_p_diff,
          "max_temp": w_temp,
          "humidity": w_humidity,
      }

      input_df = pd.DataFrame([input_data])[valid_features]
      input_scaled = scaler.transform(input_df)

      row_dict = {
          "日付": target_date,
          "気圧(hPa)": w_pressure,
          "前日気圧差(hPa)": w_p_diff,
          "最高気温(℃)": w_temp,
          "湿度(%)": w_humidity,
      }

      for name, (m, need_scale) in models.items():
        X_in = input_scaled if need_scale else input_df
        pred_val = np.clip(m.predict(X_in)[0], 0, 10)
        row_dict[name] = round(float(pred_val), 1)

      weekly_results.append(row_dict)

    df_res = pd.DataFrame(weekly_results)
    primary_model = selected_models[0]

    def get_status(score):
      if score < 4.0:
        return "⚠️ 不調注意"
      elif score < 6.0:
        return "🟡 通常"
      else:
        return "🟢 好調"

    tomorrow_score = df_res.loc[0, primary_model]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"明日の予測 ({primary_model})", f"{tomorrow_score} / 10.0")
    col2.metric("明日の前日気圧差(ΔP)", f"{df_res.loc[0, '前日気圧差(hPa)']} hPa")
    col3.metric("明日の予測湿度", f"{df_res.loc[0, '湿度(%)']} %")
    col4.metric("明日のコンディション", get_status(tomorrow_score))

    st.divider()
    st.subheader("📈 今後1週間の気分スコア & 気圧変化(ΔP) 推移")

    zoom_y = st.checkbox(
        "🔍 縦軸（気分スコア）を拡大してモデル間の差を強調する", value=True
    )

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax2 = ax1.twinx()

    model_styles = {
        "LightGBM": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
        "ラッソ回帰 (Lasso)": {"color": "#d62728", "marker": "s", "linestyle": "--"},
        "リッジ回帰 (Ridge)": {"color": "#9467bd", "marker": "^", "linestyle": "-."},
        "ベイズ線形回帰 (BayesianRidge)": {
            "color": "#ff7f0e",
            "marker": "D",
            "linestyle": ":",
        },
    }

    for name in selected_models:
      style = model_styles.get(name, {"marker": "o"})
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
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(selected_models),
        frameon=True,
        facecolor="white",
    )

    colors = ["#ff7f0e" if x < -3 else "#2ca02c" for x in df_res["前日気圧差(hPa)"]]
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

    plt.title("1週間のメンタルバイオリズム予報（モデル比較）", fontsize=14, pad=35)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("📊 モデル別 予測気分スコア比較表")
    display_cols = ["日付", "前日気圧差(hPa)", "最高気温(℃)", "湿度(%)"] + selected_models
    st.dataframe(df_res[display_cols], use_container_width=True, hide_index=True)

# ==============================================================================
# 画面2：今日のアンケート記録フォーム（スプレッドシートへ直接保存）
# ==============================================================================
elif page_mode == "📝 今日のアンケート（体調・気分）を記録":
  st.subheader("📝 今日の実際の体調・気分アンケート")
  st.info(
      "入力した内容はあなたの匿名IDに紐づいて Google スプレッドシートへ保存され、AIモデルが即座に再学習を行います。"
  )

  with st.form("daily_record_form"):
    r_col1, r_col2 = st.columns(2)
    with r_col1:
      rec_mood = st.slider(
          "★ 今日の【実際の気分スコア】 (0:最悪 〜 10:最高)", 0, 10, 7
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
        "💾 スプレッドシートに記録してAIを再学習させる",
        type="primary",
        use_container_width=True,
    )

    if submitted:
      with st.spinner("スプレッドシートへ保存＆AIモデルを再学習中..."):
        now_ts = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")
        record_payload = {
            "timestamp": now_ts,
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
        status, detail = save_record_to_gas(record_payload)
        if status == "ok":
          st.cache_data.clear()
          st.success(
              "✅ スプレッドシートへ記録し、あなたの最新データを含めてAIを再学習しました！「📊 今後1週間の気分予報＆モデル比較」に切り替えると更新されたグラフが見られます。"
          )
        else:
          st.error(
              f"❌ 保存に失敗しました（詳細: {detail}）。GASのURLやシート設定を確認してください。"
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
        st.success(
            "✅ 初期設定を保存しました！「📊 今後1週間の気分予報＆モデル比較」に切り替えると新しい基準で予測が表示されます。"
        )
      elif status == "no_gas":
        st.warning(
            "⚠️ GASのURLが未設定のため、今回の画面表示にのみ反映しました。"
        )
      else:
        st.error(
            "❌ スプレッドシートへの保存に失敗しました。GASが最新バージョンで再デプロイされているか確認してください。"
        )
