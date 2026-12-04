import argparse, platform, os
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import sklearn
from threadpoolctl import threadpool_limits
FEATURES=['ingreso_mensual_mxn','monto_original_credito_mxn','pago_mensual_mxn','plazo_original_años','tasa_interes_anual']
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('cartera'); parser.add_argument('--repeticiones',type=int,default=3); args=parser.parse_args()
    df=pd.read_csv(args.cartera,usecols=FEATURES+['incumplimiento']); y=pd.to_numeric(df.incumplimiento,errors='coerce'); ok=y.isin([0,1]); x=df.loc[ok,FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan); y=y[ok].astype(int)
    a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y); a,v,c,w=train_test_split(a,c,test_size=.25,random_state=42,stratify=c)
    imp=SimpleImputer(strategy='median'); a=imp.fit_transform(a); v=imp.transform(v)
    rows=[]; ref=None
    with threadpool_limits(limits=1):
        for rep in range(args.repeticiones):
            for jobs in ([1,2,4] if rep%2==0 else [4,2,1]):
                m=RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=30,n_jobs=jobs,random_state=42)
                t=perf_counter(); m.fit(a,c); fit=perf_counter()-t
                t=perf_counter(); p=m.predict_proba(v)[:,1]; pred=perf_counter()-t
                if ref is None: ref=p.copy()
                rows.append({'repeticion':rep+1,'trabajadores':jobs,'entrenamiento_s':fit,'inferencia_s':pred,'auc_validacion':roc_auc_score(w,p),'max_diferencia_prediccion':np.max(np.abs(p-ref)),'filas_entrenamiento':len(a),'filas_validacion':len(v)})
    out=Path(__file__).resolve().parent; raw=pd.DataFrame(rows); raw.to_csv(out/'hpc_mediciones.csv',index=False)
    s=raw.groupby('trabajadores').agg(entrenamiento_s=('entrenamiento_s','median'),inferencia_s=('inferencia_s','median'),auc=('auc_validacion','median'),max_diferencia=('max_diferencia_prediccion','max')); s['aceleracion']=s.loc[1,'entrenamiento_s']/s.entrenamiento_s; s['reduccion_pct']=100*(1-s.entrenamiento_s/s.loc[1,'entrenamiento_s']); s.to_csv(out/'hpc_resumen.csv')
    (out/'hpc_entorno.txt').write_text(f'Python {platform.python_version()}\nSO {platform.platform()}\nCPU visibles {os.cpu_count()}\nscikit-learn {sklearn.__version__}\nFilas originales {len(df)}\nFilas elegibles {len(y)}\nRepeticiones {args.repeticiones}\n',encoding='utf-8'); print(s.to_string())
if __name__=='__main__': main()
