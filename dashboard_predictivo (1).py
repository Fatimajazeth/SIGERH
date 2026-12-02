"""SIGERH: prospectiva de cortes sintéticos, sin seguimiento longitudinal."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

VINO, VERDE, ORO, ROSA, GRIS = '#760E30','#245B43','#A47725','#B85C7A','#81756B'
IND = {'Atraso registrado (%)':'atraso','Carga de pago media (%)':'carga_pago_pct','Etiqueta original de incumplimiento (%)':'evento'}

def mensual(df, col):
    return df.groupby('mes')[col].mean().sort_index().asfreq('MS')

def estimar(y, h):
    y=np.asarray(y,float)
    def pred(a, n, modelo):
        if modelo=='Último valor': return np.repeat(a[-1],n)
        if modelo=='Media móvil (6 meses)': return np.repeat(a[-6:].mean(),n)
        return np.resize(a[-12:],n)
    modelos=['Último valor','Media móvil (6 meses)','Estacional (12 meses)']
    errores={m:[] for m in modelos}
    for k in range(24,len(y)-h+1):
        for m in modelos: errores[m].extend(abs(y[k:k+h]-pred(y[:k],h,m)))
    mae={m:float(np.mean(v)) for m,v in errores.items()}
    mejor=min(mae,key=mae.get)
    return pred(y,h,mejor),mejor,mae

def cuota(s,t,n):
    r=t/1200
    return s*r/(-np.expm1(-n*np.log1p(r)))

def dashboard_predictivo(d, escenario, conjunto, preparar_figura, cartera):
    st.subheader('Inteligencia predictiva hipotecaria')
    st.caption('SIGERH / Prospectiva de cartera sintética · Análisis general y territorial')
    st.info('Cortes mensuales de créditos distintos, no seguimiento de los mismos acreditados. Pronósticos exploratorios; no representan riesgo real ni amplían el horizonte del MPRH. Filtros propios de este tablero.')
    base=cartera.copy()
    base['mes']=pd.to_datetime(base.fecha_corte,dayfirst=True,errors='coerce').dt.to_period('M').dt.to_timestamp()
    base=base.dropna(subset=['mes'])
    base['atraso']=100*base.meses_atraso.gt(0)
    base['evento']=100*base.incumplimiento
    a,b,c=st.columns([2,1,2])
    alcs=a.multiselect('Alcaldías (vacío = todas)',sorted(base.alcaldia.unique()),key='dp_alcs')
    h=b.selectbox('Horizonte (meses)',[3,6,12],index=1,key='dp_h')
    nombre=c.selectbox('Indicador prospectivo',list(IND),key='dp_ind')
    col=IND[nombre]; v=base[base.alcaldia.isin(alcs)] if alcs else base
    y=mensual(v,col)
    if len(y)<36 or y.isna().any(): st.warning('Serie mensual insuficiente o incompleta.'); return
    p,modelo,mae=estimar(y,h); futuro=pd.date_range(y.index[-1]+pd.offsets.MonthBegin(),periods=h,freq='MS')
    st.caption(f'Último corte: {y.index[-1]:%m/%Y} · {len(y)} meses · {len(v):,} registros en todos los cortes seleccionados')
    k=st.columns(4)
    k[0].metric('Registros analizados',f'{len(v):,}')
    k[1].metric('Último corte',f'{y.iloc[-1]:.2f}%')
    k[2].metric('Proyección final',f'{p[-1]:.2f}%',f'{p[-1]-y.iloc[-1]:+.2f} pp',delta_color='off')
    k[3].metric('MAE retrospectivo',f'{mae[modelo]:.2f} pp')
    def mostrar(fig,key,altura=330):
        preparar_figura(fig,altura)
        fig.update_layout(paper_bgcolor='#FFFDF9',plot_bgcolor='#FFFDF9',margin=dict(l=20,r=20,t=15,b=65),legend=dict(orientation='h',y=-.24),hovermode='closest')
        st.plotly_chart(fig,use_container_width=True,key=key)
    st.markdown('#### 01 · Evolución y pronóstico del indicador')
    f=go.Figure(); f.add_scatter(x=y.index,y=y.values,name='Cortes sintéticos',line=dict(color=VERDE,width=2.5)); f.add_scatter(x=[y.index[-1],*futuro],y=[y.iloc[-1],*p],name='Pronóstico',mode='lines+markers',line=dict(color=VINO,width=3,dash='dash')); f.add_vrect(x0=y.index[-1],x1=futuro[-1],fillcolor=VINO,opacity=.045,line_width=0); f.update_yaxes(title=nombre,ticksuffix='%'); mostrar(f,'dp_1',390)
    st.caption(f'Modelo seleccionado: {modelo}. MAE de trayectorias de {h} meses mediante ventanas cronológicas expansivas; selección y evaluación sobre las mismas ventanas, sin prueba externa.')
    iz,de=st.columns(2)
    with iz:
        st.markdown('#### 02 · Comparativo territorial')
        rows=[]
        for alc,g in base.groupby('alcaldia'):
            z=mensual(g,col)
            if len(z)>=36 and not z.isna().any(): rows.append((alc,estimar(z,h)[0][-1]))
        r=pd.DataFrame(rows,columns=['alcaldia','valor']).sort_values('valor')
        f=go.Figure(go.Bar(x=r.valor,y=r.alcaldia,orientation='h',marker_color=[VINO if not alcs or a in alcs else '#CDBDB5' for a in r.alcaldia],hovertemplate='%{y}: %{x:.2f}%<extra></extra>')); f.update_xaxes(ticksuffix='%'); mostrar(f,'dp_2',480)
        st.caption('Todas las alcaldías como referencia; selección resaltada. Proyección de cada serie por separado.')
    with de:
        st.markdown('#### 03 · Salario mínimo y UMA')
        macro=base.groupby('mes')[['salario_minimo_mensual_mxn','uma_mensual_mxn']].median()
        f=go.Figure(); f.add_scatter(x=macro.index,y=macro.iloc[:,0],name='Salario mínimo mensual',line=dict(color=VERDE,width=3)); f.add_scatter(x=macro.index,y=macro.iloc[:,1],name='UMA mensual',line=dict(color=VINO,width=3,dash='dot')); f.update_yaxes(title='MXN mensuales'); mostrar(f,'dp_3',480)
        st.caption('Valores de referencia de la base, comunes a las alcaldías; no se extrapolan ni se verificaron contra fuentes oficiales.')
    ultimo=v[v.mes.eq(y.index[-1])]
    iz,de=st.columns(2)
    with iz:
        st.markdown('#### 04 · Vulnerabilidad y atraso')
        g=ultimo.groupby('grupo_vulnerabilidad').atraso.agg(['mean','size']); g=g[g['size']>=5].sort_values('mean')
        f=go.Figure(go.Bar(x=g['mean'],y=g.index,orientation='h',marker_color=ORO,customdata=g['size'],hovertemplate='%{y}: %{x:.1f}% · n=%{customdata}<extra></extra>')); f.update_xaxes(ticksuffix='%'); mostrar(f,'dp_4',370)
        st.caption('Último corte, grupos con al menos 5 registros; asociación descriptiva, no causal.')
    with de:
        st.markdown('#### 05 · Alternativas de reestructuración')
        eleg=ultimo[(ultimo.saldo_actual_mxn>0)&(ultimo.meses_restantes_para_vencer>0)&(ultimo.ingreso_mensual_mxn>0)&(ultimo.tasa_interes_anual>=0)]
        if eleg.empty: st.info('Sin registros aptos para el ejercicio financiero.')
        else:
            extension=st.slider('Ampliación hipotética (meses)',0,120,60,key='dp_ext'); quita=st.slider('Condonación hipotética (%)',0,30,10,key='dp_quita')
            s=eleg.saldo_actual_mxn.to_numpy(float); t=eleg.tasa_interes_anual.to_numpy(float); n=eleg.meses_restantes_para_vencer.to_numpy(float); ingreso=eleg.ingreso_mensual_mxn.to_numpy(float)
            # Tasas cero se tratan por separado para evitar división por cero.
            def q(s,n):
                out=s/n; mask=t>0; out[mask]=cuota(s[mask],t[mask],n[mask]); return out
            vals=[q(s,n),q(s,n+extension),q(s*(1-quita/100),n+extension)]
            cargas=[float(np.median(100*a/ingreso)) for a in vals]
            f=go.Figure(go.Bar(x=['Referencia fija','Ampliación','Ampliación + quita'],y=cargas,marker_color=[VINO,ORO,VERDE],text=[f'{a:.1f}%' for a in cargas],textposition='auto')); f.update_yaxes(title='Carga mediana (%)'); mostrar(f,'dp_5',300)
            st.caption(f'n={len(eleg):,} del último corte. Cuota fija hipotética en pesos, sin indexación, seguros ni comisiones; no acredita elegibilidad. Ampliar plazo puede elevar el costo total.')
    st.markdown('#### Lectura ejecutiva')
    st.write(f'El indicador seleccionado pasa de {y.iloc[-1]:.2f}% a {p[-1]:.2f}% en {h} meses según {modelo}. La diferencia es {p[-1]-y.iloc[-1]:+.2f} puntos porcentuales. La proyección describe cortes sintéticos agregados, no probabilidades individuales.')
    with st.expander('Metodología, validación y descarga'):
        st.dataframe(pd.DataFrame({'Modelo':list(mae),'MAE (pp)':list(mae.values())}),hide_index=True,use_container_width=True)
        st.caption('Sin intervalos de predicción calibrados. El ejercicio de reestructuración no estima reducción del incumplimiento ni impacto causal. El MPRH conserva su horizonte de seis meses y sus filtros propios.')
        st.download_button('Descargar pronóstico CSV',pd.DataFrame({'mes':futuro,'indicador':nombre,'proyeccion_pct':p,'modelo':modelo,'alcaldias':'; '.join(alcs) or 'Todas'}).to_csv(index=False).encode('utf-8-sig'),'SIGERH_prospectiva.csv','text/csv',key='dp_export')
    with st.expander('Referencia MPRH a seis meses (filtros laterales)'):
        st.caption(f'{escenario} / {conjunto} · independiente del pronóstico mensual')
        if len(d): st.metric('Frecuencia de eventos simulados',f'{d.etiqueta_simulada.mean():.2%}')
        else: st.info('Sin registros MPRH para los filtros laterales.')
