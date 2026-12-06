"""AIP-04 Token Generation Decay: reproducible per-token analysis pipeline.

Input observations must come from measured token-generation runs. The pipeline
never creates or substitutes synthetic timing observations.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = PROJECT_ROOT / 'data' / 'token_generation_timings_run2_clean.csv'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
STATIC_DIR = OUTPUT_DIR / 'static'
ANIMATION_DIR = OUTPUT_DIR / 'animations'
TABLE_DIR = OUTPUT_DIR / 'tables'
REQUIRED_COLUMNS = ['sequence_id','token_position','timestamp_ms','inter_token_latency_ms','token_rate','workload_group']
IDENTITY_COLUMNS = ['sequence_id','token_position','timestamp_ms','workload_group']
NUMERIC_COLUMNS = ['token_position','timestamp_ms','inter_token_latency_ms','token_rate']


def load_dataset(path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = path or SOURCE_FILE
    if not path.exists():
        raise FileNotFoundError(
            'No measured dataset found. Run collect_token_timings.py first; '
            'it will create data/token_generation_timings.csv.'
        )
    data = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError('Dataset is missing required columns: ' + ', '.join(missing))
    if data.empty:
        raise ValueError('The token timing dataset is empty.')
    return data, {
        'source_file': path.name, 'source_rows': int(len(data)),
        'source_columns': int(len(data.columns)),
        'missing_values_before': int(data[REQUIRED_COLUMNS].isna().sum().sum()),
        'duplicate_rows_before': int(data.duplicated().sum()),
        'dataset_provenance': 'Locally measured token-generation timings; see README and collection metadata.'
    }


def apply_unique_filter(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Keep a reproducible subset of the first configured model family if the
    # optional model_name column exists. Current collector uses GPT-2 only.
    if 'model_name' in data.columns:
        value = str(data['model_name'].dropna().iloc[0]) if data['model_name'].notna().any() else 'unknown'
        filtered = data[data['model_name'].astype(str) == value].copy()
        column = 'model_name'
    else:
        filtered = data.copy()
        value = 'all recorded model runs'
        column = 'all_records'
    if filtered.empty:
        raise ValueError('The configured model subset contains no observations.')
    return filtered, {'column': column, 'operator': '==', 'value': value,
                      'status': 'Applied to the collected dataset',
                      'rows_before': int(len(data)), 'rows_after': int(len(filtered)),
                      'rows_excluded': int(len(data)-len(filtered))}


def clean_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    before = len(data)
    cleaned = data.copy()
    duplicates = int(cleaned.duplicated(subset=['sequence_id','token_position']).sum())
    cleaned = cleaned.drop_duplicates(subset=['sequence_id','token_position'], keep='first')
    conversion_failures = 0
    for col in NUMERIC_COLUMNS:
        old_nonnull = cleaned[col].notna().sum()
        cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')
        conversion_failures += int(old_nonnull - cleaned[col].notna().sum())
    cleaned['sequence_id'] = cleaned['sequence_id'].astype(str)
    cleaned['workload_group'] = cleaned['workload_group'].astype(str)
    invalid = (cleaned['token_position'] < 1) | (cleaned['timestamp_ms'] < 0) | (cleaned['inter_token_latency_ms'] <= 0) | (cleaned['token_rate'] <= 0)
    invalid_count = int(invalid.fillna(False).sum())
    # Position 1 is retained as the first-token event; its inter-token latency and
    # decode rate are intentionally blank because it is not an inter-token interval.
    cleaned = cleaned.dropna(subset=IDENTITY_COLUMNS)
    invalid = (cleaned['token_position'] < 1) | (cleaned['timestamp_ms'] < 0)
    later = cleaned['token_position'] > 1
    invalid = invalid | (later & ((cleaned['inter_token_latency_ms'] <= 0) | (cleaned['token_rate'] <= 0) | cleaned['inter_token_latency_ms'].isna() | cleaned['token_rate'].isna()))
    invalid_count = int(invalid.fillna(False).sum())
    cleaned = cleaned[~invalid].copy()
    cleaned['token_position'] = cleaned['token_position'].astype(int)
    if cleaned['token_rate'].notna().sum() < 3:
        raise ValueError('At least three valid per-token timing observations are required.')
    summary = {
        'rows_before_cleaning': int(before), 'exact_duplicates_removed': duplicates,
        'numeric_conversion_failures': conversion_failures,
        'invalid_rows_flagged_and_excluded': invalid_count,
        'missing_values_after_cleaning': int(cleaned[REQUIRED_COLUMNS].isna().sum().sum()),
        'rows_after_cleaning': int(len(cleaned)),
        'valid_decode_intervals': int(cleaned.token_rate.notna().sum()),
        'rows_excluded_during_cleaning': int(before-len(cleaned)),
        'cleaning_note': 'Duplicate sequence-position pairs and nonpositive/invalid timing values are excluded. Original CSV is preserved.'
    }
    return cleaned, summary


def descriptive_statistics(data: pd.DataFrame) -> dict[str, Any]:
    results = {}
    for col in ['first_token_latency_ms','inter_token_latency_ms','token_rate']:
        s = data[col].dropna().astype(float)
        q1, q3 = s.quantile([.25,.75]); iqr = q3-q1
        outliers = (s < q1-1.5*iqr) | (s > q3+1.5*iqr)
        results[col] = {
            'count': int(s.size), 'mean': float(s.mean()), 'median': float(s.median()),
            'std_sample': float(s.std(ddof=1)) if s.size > 1 else None,
            'variance_sample': float(s.var(ddof=1)) if s.size > 1 else None,
            'skewness': (float(s.skew()) if pd.notna(s.skew()) else None) if s.size > 2 else None,
            'minimum': float(s.min()), 'maximum': float(s.max()),
            'range': float(s.max()-s.min()), 'iqr': float(iqr),
            'outlier_count_iqr': int(outliers.sum())
        }
    return results


def correlation_results(data: pd.DataFrame) -> dict[str, Any]:
    cols = ['token_position','inter_token_latency_ms','token_rate']
    matrix = data[cols].corr(method='spearman').round(4)
    matrix = matrix.astype(object).where(pd.notna(matrix), None)
    return {'method':'Spearman rank correlation', 'matrix':matrix.to_dict()}


def group_comparison(data: pd.DataFrame) -> list[dict[str, Any]]:
    rows=[]
    for name, part in data.groupby('workload_group', dropna=False):
        rows.append({'name':str(name),'count':int(part.token_rate.notna().sum()),
                     'mean_latency_ms':float(part.inter_token_latency_ms.mean()),
                     'median_latency_ms':float(part.inter_token_latency_ms.median()),
                     'mean_token_rate':float(part.token_rate.mean()),
                     'sequence_count':int(part.sequence_id.nunique())})
    return rows


def token_position_profile(data: pd.DataFrame) -> list[dict[str, Any]]:
    rate_data=data.dropna(subset=['token_rate','inter_token_latency_ms'])
    profile = rate_data.groupby('token_position').agg(
        mean_rate=('token_rate','mean'), median_rate=('token_rate','median'),
        mean_latency=('inter_token_latency_ms','mean'), count=('token_rate','size')
    ).reset_index().sort_values('token_position')
    return [{'token_position':int(r['token_position']),'mean_rate':float(r['mean_rate']),
             'median_rate':float(r['median_rate']),'mean_latency':float(r['mean_latency']),
             'count':int(r['count'])} for _,r in profile.iterrows()]


def _save_graphs(data: pd.DataFrame) -> list[str]:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    files=[]
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(data.inter_token_latency_ms.dropna(),bins=30,edgecolor='black')
    ax.set(title='Distribution of Inter-Token Latency',xlabel='Inter-token latency (ms)',ylabel='Token observations')
    fig.tight_layout(); p=STATIC_DIR/'01_inter_token_latency_distribution.png'; fig.savefig(p,dpi=160); plt.close(fig); files.append(p.name)
    groups=sorted(data.workload_group.unique()); vals=[data.loc[data.workload_group==g,'token_rate'].dropna().to_numpy() for g in groups]
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot(vals,tick_labels=groups)
    ax.set(title='Token Generation Rate by Workload Group',xlabel='Workload group',ylabel='Tokens per second')
    fig.tight_layout(); p=STATIC_DIR/'02_token_rate_by_workload.png'; fig.savefig(p,dpi=160); plt.close(fig); files.append(p.name)
    profile=data.dropna(subset=['token_rate']).groupby('token_position').token_rate.mean()
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(profile.index,profile.values,marker='o',markersize=3)
    ax.set(title='Mean Token Generation Rate Across Token Positions',xlabel='Generated token position',ylabel='Mean tokens per second')
    fig.tight_layout(); p=STATIC_DIR/'03_token_rate_position_profile.png'; fig.savefig(p,dpi=160); plt.close(fig); files.append(p.name)
    return files


def _write_animation(filename: str, title: str, description: str, payload: dict[str, Any], x_label: str, y_label: str) -> str:
    ANIMATION_DIR.mkdir(parents=True,exist_ok=True)
    data_json=json.dumps(payload, allow_nan=False)
    html='''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>TITLE</title><style>body{font:15px Arial,sans-serif;color:#24324a;margin:20px}canvas{width:100%;max-width:900px;border:1px solid #d8deea;border-radius:8px}button{padding:9px 16px;margin:8px 5px 0 0;border:0;border-radius:5px;background:#263b70;color:white;cursor:pointer}#status{color:#63718a}</style></head><body><h2>TITLE</h2><p>DESC</p><canvas id="plot" width="900" height="440"></canvas><div><button onclick="play()">Play</button><button onclick="pause()">Pause</button><button onclick="restart()">Restart</button></div><p id="status">Ready</p><script>const payload=PAYLOAD;let frame=0,timer=null;const c=document.getElementById('plot'),ctx=c.getContext('2d');function draw(){ctx.clearRect(0,0,c.width,c.height);const rows=payload.rows;const shown=rows.slice(0,frame);const all=rows.map(r=>r.x);const maxX=Math.max(...all,1),maxY=Math.max(...rows.map(r=>r.y),1);const L=75,R=30,T=35,B=65,W=c.width-L-R,H=c.height-T-B;ctx.strokeStyle='#667';ctx.beginPath();ctx.moveTo(L,T);ctx.lineTo(L,T+H);ctx.lineTo(L+W,T+H);ctx.stroke();ctx.fillStyle='#24324a';ctx.font='14px Arial';ctx.fillText('X_LABEL',L,T-12);ctx.fillText('Y_LABEL',L,T+H+42);ctx.fillText('Frame '+frame+' / '+rows.length,L+W-130,T-12);ctx.strokeStyle='#2f6eaa';ctx.lineWidth=3;ctx.beginPath();shown.forEach((r,i)=>{const x=L+r.x/maxX*W,y=T+H-r.y/maxY*H;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();shown.forEach(r=>{const x=L+r.x/maxX*W,y=T+H-r.y/maxY*H;ctx.fillStyle='#d18a37';ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill()});document.getElementById('status').textContent=frame?'Showing '+frame+' measured positions':'Ready to play'}function play(){if(timer)return;if(frame>=payload.rows.length)frame=0;timer=setInterval(()=>{frame++;draw();if(frame>=payload.rows.length)pause()},250)}function pause(){if(timer)clearInterval(timer);timer=null}function restart(){pause();frame=0;draw()}draw();</script></body></html>'''
    html=html.replace('TITLE',title).replace('DESC',description).replace('PAYLOAD',data_json).replace('X_LABEL',x_label).replace('Y_LABEL',y_label)
    (ANIMATION_DIR/filename).write_text(html,encoding='utf-8')
    return filename


def _save_animations(data: pd.DataFrame, profile: list[dict[str, Any]]) -> list[str]:
    # Animation 1: cumulative reveal of mean speed by generated token position.
    rows=[{'x':r['token_position'],'y':r['mean_rate']} for r in profile]
    a1=_write_animation('01_token_position_progression.html','Animation 1 — Token-Position Progression',
        'The chart progressively reveals the mean measured generation rate at each token position. X-axis: token position; Y-axis: tokens per second.',{'rows':rows},'Token position','Mean tokens per second')
    # Animation 2: add one measured sequence per frame, preserving separate lines.
    seqs=[]
    for sid,part in data.dropna(subset=['token_rate']).groupby('sequence_id'):
        part=part.sort_values('token_position')
        seqs.append({'name':str(sid),'group':str(part.workload_group.iloc[0]),
                     'rows':[{'x':int(r.token_position),'y':float(r.token_rate)} for r in part.itertuples(index=False)]})
    seqs=seqs[:12]
    ANIMATION_DIR.mkdir(parents=True,exist_ok=True)
    payload=json.dumps({'series':seqs},allow_nan=False)
    html='''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Sequence Comparison</title><style>body{font:15px Arial,sans-serif;color:#24324a;margin:20px}canvas{width:100%;max-width:900px;border:1px solid #d8deea;border-radius:8px}button{padding:9px 16px;margin:8px 5px 0 0;border:0;border-radius:5px;background:#263b70;color:white;cursor:pointer}#status{color:#63718a}</style></head><body><h2>Animation 2 — Sequence Comparison</h2><p>Each frame adds one measured sequence as a separate line. The legend identifies sequence and workload group. Up to 12 sequences are displayed; all observations remain in the CSV.</p><canvas id="plot" width="900" height="460"></canvas><div><button onclick="play()">Play</button><button onclick="pause()">Pause</button><button onclick="restart()">Restart</button></div><p id="status">Ready</p><script>const payload=PAYLOAD;let frame=0,timer=null;const c=document.getElementById('plot'),ctx=c.getContext('2d');const colors=['#2f6eaa','#d18a37','#39866b','#9a5aa5','#bd5360','#697a35','#477c91','#ad7d42','#6d68a8','#4c8a78','#b05d8d','#718096'];function draw(){ctx.clearRect(0,0,c.width,c.height);const all=payload.series.flatMap(s=>s.rows);const maxX=Math.max(...all.map(r=>r.x),1),maxY=Math.max(...all.map(r=>r.y),1);const L=75,R=30,T=35,B=65,W=c.width-L-R,H=c.height-T-B;ctx.strokeStyle='#667';ctx.beginPath();ctx.moveTo(L,T);ctx.lineTo(L,T+H);ctx.lineTo(L+W,T+H);ctx.stroke();ctx.fillStyle='#24324a';ctx.font='14px Arial';ctx.fillText('Token position',L,T-12);ctx.fillText('Tokens per second',L,T+H+42);ctx.fillText('Sequences revealed: '+frame+' / '+payload.series.length,L+W-210,T-12);payload.series.slice(0,frame).forEach((s,i)=>{ctx.strokeStyle=colors[i%colors.length];ctx.lineWidth=2;ctx.beginPath();s.rows.forEach((r,j)=>{const x=L+r.x/maxX*W,y=T+H-r.y/maxY*H;if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();ctx.fillStyle=colors[i%colors.length];ctx.font='11px Arial';ctx.fillText(s.name+' ('+s.group+')',L+(i%2)*W/2,T+H+57+Math.floor(i/2)*13)});document.getElementById('status').textContent=frame?'Showing '+frame+' sequences':'Ready to play'}function play(){if(timer)return;if(frame>=payload.series.length)frame=0;timer=setInterval(()=>{frame++;draw();if(frame>=payload.series.length)pause()},700)}function pause(){if(timer)clearInterval(timer);timer=null}function restart(){pause();frame=0;draw()}draw();</script></body></html>'''.replace('PAYLOAD',payload)
    (ANIMATION_DIR/'02_sequence_comparison.html').write_text(html,encoding='utf-8')
    return [a1,'02_sequence_comparison.html']


def run_pipeline() -> dict[str, Any]:
    original, load = load_dataset()
    filtered, filt = apply_unique_filter(original)
    cleaned, cleaning = clean_dataset(filtered)
    stats = descriptive_statistics(cleaned)
    corr = correlation_results(cleaned)
    groups = group_comparison(cleaned)
    profile = token_position_profile(cleaned)
    graphs = _save_graphs(cleaned)
    animations = _save_animations(cleaned,profile)
    OUTPUT_DIR.mkdir(exist_ok=True); TABLE_DIR.mkdir(parents=True,exist_ok=True)
    cleaned.to_csv(OUTPUT_DIR/'cleaned_token_timings.csv',index=False)
    result={'load':load,'filter':filt,'cleaning':cleaning,'statistics':stats,
            'correlations':corr,'group_results':groups,'token_position_profile':profile,
            'sequence_count':int(cleaned.sequence_id.nunique()),'token_count':int(len(cleaned)),
            'graph_files':graphs,'animation_files':animations,
            'preview':cleaned.head(12).replace({np.nan:None}).to_dict(orient='records')}
    (TABLE_DIR/'analysis_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return result
