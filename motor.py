import pandas as pd
import numpy as np
from time import perf_counter
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, accuracy_score, precision_recall_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
FEATURES=['ingreso_mensual_mxn','monto_original_credito_mxn','pago_mensual_mxn','plazo_original_años','tasa_interes_anual']
UMBRAL_RIESGO = 0.27  # referencia histórica; no se usa para alertas nuevas

def metricas(y,p,u):
    z=p>=u
    return {'AUC-ROC':roc_auc_score(y,p),'PR-AUC':average_precision_score(y,p),'Precisión':precision_score(y,z,zero_division=0),'Recall':recall_score(y,z,zero_division=0),'F1':f1_score(y,z,zero_division=0),'Exactitud':accuracy_score(y,z)}

def entrenar(df):
    x=df[FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan); y=pd.to_numeric(df.incumplimiento,errors='coerce'); ok=y.isin([0,1]); x=x[ok]; y=y[ok].astype(int)
    a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    a,v,c,w=train_test_split(a,c,test_size=.25,random_state=42,stratify=c)
    models={'Logística':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=500)), 'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=30,n_jobs=2,random_state=42))}
    scores={}; detalles=[]; umbrales={}
    for k,m in models.items():
        inicio=perf_counter(); m.fit(a,c); tiempo=perf_counter()-inicio
        p=m.predict_proba(v)[:,1]; scores[k]=roc_auc_score(w,p)
        pr,re,th=precision_recall_curve(w,p); f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-15)
        u=float(th[np.argmax(f)]); umbrales[k]=u
        detalles.append({'Modelo':k,'Umbral':u,'Entrenamiento (s)':tiempo,**metricas(w,p,u)})
    best=max(scores,key=scores.get); m=models[best]; u=umbrales[best]; inicio=perf_counter(); p=m.predict_proba(b)[:,1]; inferencia=perf_counter()-inicio
    m.umbral_riesgo_=u; m.validacion_=detalles; m.confusion_=confusion_matrix(d,p>=u,labels=[0,1]); m.tamanos_=[len(a),len(v),len(b)]; m.inferencia_s_=inferencia
    imp=permutation_importance(m,v,w,scoring='roc_auc',n_repeats=3,random_state=42,n_jobs=1)
    m.importancia_=pd.DataFrame({'Variable':FEATURES,'Disminución AUC':imp.importances_mean,'Desviación':imp.importances_std}).sort_values('Disminución AUC',ascending=False)
    return m,best,scores,metricas(d,p,u)

def cuota(saldo,tasa,meses):
    r=tasa/1200
    return saldo/meses if r==0 else saldo*r/(1-(1+r)**(-meses))
import pandas as pd
import numpy as np
from time import perf_counter
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, accuracy_score, precision_recall_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
FEATURES=['ingreso_mensual_mxn','monto_original_credito_mxn','pago_mensual_mxn','plazo_original_años','tasa_interes_anual']
UMBRAL_RIESGO = 0.27  # referencia histórica; no se usa para alertas nuevas

def metricas(y,p,u):
    z=p>=u
    return {'AUC-ROC':roc_auc_score(y,p),'PR-AUC':average_precision_score(y,p),'Precisión':precision_score(y,z,zero_division=0),'Recall':recall_score(y,z,zero_division=0),'F1':f1_score(y,z,zero_division=0),'Exactitud':accuracy_score(y,z)}

def entrenar(df):
    x=df[FEATURES].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan); y=pd.to_numeric(df.incumplimiento,errors='coerce'); ok=y.isin([0,1]); x=x[ok]; y=y[ok].astype(int)
    a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    a,v,c,w=train_test_split(a,c,test_size=.25,random_state=42,stratify=c)
    models={'Logística':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=500)), 'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=80,max_depth=10,min_samples_leaf=30,n_jobs=2,random_state=42))}
    models['Red neuronal MLP'] = make_pipeline(
        SimpleImputer(strategy='median'), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32,16), activation='relu',
                      solver='adam', max_iter=150, early_stopping=True,
                      validation_fraction=0.1, n_iter_no_change=12,
                      random_state=42))
    scores={}; detalles=[]; umbrales={}
    for k,m in models.items():
        inicio=perf_counter(); m.fit(a,c); tiempo=perf_counter()-inicio
        p=m.predict_proba(v)[:,1]; scores[k]=roc_auc_score(w,p)
        pr,re,th=precision_recall_curve(w,p); f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-15)
        u=float(th[np.argmax(f)]); umbrales[k]=u
        detalles.append({'Modelo':k,'Umbral':u,'Entrenamiento (s)':tiempo,**metricas(w,p,u)})
    best=max(scores,key=scores.get); m=models[best]; u=umbrales[best]; inicio=perf_counter(); p=m.predict_proba(b)[:,1]; inferencia=perf_counter()-inicio
    m.umbral_riesgo_=u; m.validacion_=detalles; m.confusion_=confusion_matrix(d,p>=u,labels=[0,1]); m.tamanos_=[len(a),len(v),len(b)]; m.inferencia_s_=inferencia
    imp=permutation_importance(m,v,w,scoring='roc_auc',n_repeats=3,random_state=42,n_jobs=1)
    m.importancia_=pd.DataFrame({'Variable':FEATURES,'Disminución AUC':imp.importances_mean,'Desviación':imp.importances_std}).sort_values('Disminución AUC',ascending=False)
    return m,best,scores,metricas(d,p,u)

def cuota(saldo,tasa,meses):
    r=tasa/1200
    return saldo/meses if r==0 else saldo*r/(1-(1+r)**(-meses))
