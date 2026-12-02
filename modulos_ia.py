import pandas as pd
import streamlit as st
import unicodedata
from motor import entrenar, FEATURES, cuota

@st.cache_resource(show_spinner='Entrenando experimento independiente...')
def modelo(df):
    return entrenar(df)

def prediccion(cartera):
    st.header('Clasificador experimental independiente')
    st.warning('Etiqueta original incumplimiento de la cartera sintética; no equivale al evento MPRH a seis meses. Sin validación real ni garantía temporal.')
    if st.button('Entrenar / recuperar modelo', key='ia_train'):
        st.session_state['ia_ready']=True
    if not st.session_state.get('ia_ready'): return
    m,n,v,t=modelo(cartera[FEATURES+['incumplimiento']])
    st.write('Modelo seleccionado por AUC de validación:',n)
    u = m.umbral_riesgo_
    st.subheader('Comparación de modelos en validación')
    st.dataframe(pd.DataFrame(m.validacion_).round(4), hide_index=True, use_container_width=True)
    st.caption('MLP: capas ocultas de 32 y 16 neuronas, ReLU y Adam; parada temprana con una fracción interna del entrenamiento. La selección externa utiliza AUC-ROC.')
    st.subheader('Evaluación del modelo seleccionado en prueba')
    st.dataframe(pd.DataFrame([t],index=[f'Prueba, umbral {u:.2f}']))
    st.caption('División aleatoria estratificada 60/20/20; no es evaluación temporal. PR-AUC se reporta como precisión promedio.')
    with st.expander('Detalles técnicos del experimento'):
        st.write('Registros de entrenamiento, validación y prueba:', m.tamanos_)
        st.write(f'Tiempo de inferencia en prueba: {m.inferencia_s_:.4f} s')
        st.dataframe(pd.DataFrame(m.confusion_, index=['Real 0','Real 1'], columns=['Predicho 0','Predicho 1']))
        st.dataframe(m.importancia_.round(4), hide_index=True)
        st.caption('Importancia por permutación en validación; no implica causalidad.')
    labels=['Ingreso mensual MXN','Monto original MXN','Pago mensual MXN','Plazo original (años)','Tasa anual (%)']
    with st.form('ia_form'):
        values=[st.number_input(label,min_value=0.0,value=float(pd.to_numeric(cartera[f],errors='coerce').median()),key='ia_'+f) for f,label in zip(FEATURES,labels)]
        submitted=st.form_submit_button('Calcular puntuación')
    if submitted:
        if any(x<=0 for x in values[:4]): st.error('Los primeros cuatro valores deben ser positivos.'); return
        x=pd.DataFrame([values],columns=FEATURES)
        if any(not pd.to_numeric(cartera[f],errors='coerce').min()<=x[f].iloc[0]<=pd.to_numeric(cartera[f],errors='coerce').max() for f in FEATURES): st.warning('Caso fuera del rango observado; interpretación especialmente limitada.')
        p = float(m.predict_proba(x)[0,1])
        st.metric('Puntuación experimental (no calibrada)', f'{p:.2%}')
        st.write(f'Umbral de alerta: {u:.2%}')

        if p >= u:
            st.warning('Alerta preventiva: requiere revisión humana.')
        else:
            st.info('Sin alerta según el umbral experimental. No garantiza ausencia de riesgo.')

        st.caption('Umbral seleccionado mediante F1 en validación. No utilizar para rechazar créditos ni tomar decisiones automatizadas.')

def norm(x):
    return ''.join(c for c in unicodedata.normalize('NFD',str(x).lower()) if unicodedata.category(c)!='Mn')

# Clasificación híbrida: reglas explícitas y recuperación de intención por TF-IDF.
from functools import lru_cache
import re
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

INTENCIONES = {
 'cantidad':['cuantos creditos hay','numero de prestamos','total de hipotecas','cantidad de registros'],
 'ingreso':['cuanto ganan los acreditados','ingreso mensual promedio','salario de los deudores','sueldo mediano'],
 'pago':['cuanto pagan al mes','mensualidad promedio','cuota hipotecaria mediana'],
 'saldo':['cuanto deben','saldo pendiente total','deuda restante promedio'],
 'carga':['proporcion del ingreso destinada a la hipoteca','carga financiera','esfuerzo de pago'],
 'atraso':['problemas para pagar la hipoteca','dificultades para cumplir pagos','zonas con dificultades de pago','creditos con atraso','morosidad registrada','pagos atrasados','quienes estan en mora'],
 'incumplimiento':['frecuencia de incumplimiento','etiqueta original de impago'],
 'riesgo':['riesgo alto mprh','nivel alto experimental','alertas del modelo mprh'],
 'uma':['que es la uma','unidad de medida y actualizacion'],
 'reestructura':['como reducir mi mensualidad','reestructurar credito','ampliar plazo','condonacion de deuda'],
 'metricas':['que es auc roc','recall precision f1','metricas del clasificador'],
}
@lru_cache(maxsize=1)
def _nlp():
    pairs=[(k,norm(t)) for k,ts in INTENCIONES.items() for t in ts]
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True)
    return v,v.fit_transform([t for k,t in pairs]),[k for k,t in pairs]

def detectar_intencion(q):
    v,m,keys=_nlp(); scores=cosine_similarity(v.transform([norm(q)]),m)[0]
    ranks=sorted(((max(scores[i] for i,k in enumerate(keys) if k==key),key) for key in INTENCIONES),reverse=True)
    return ranks[0][1] if ranks[0][0]>=.30 and ranks[0][0]-ranks[1][0]>=.07 else None

def respuesta(q,cartera,d,escenario,conjunto,ctx=None):
    ctx={} if ctx is None else ctx
    qn=norm(q).strip()
    if len(qn)>1000: return 'Por favor, formula una consulta de hasta 1,000 caracteres.'
    if re.fullmatch(r'[¿¡!?.\s]*(hola|buenos dias|buenas tardes|buenas noches|gracias)[!?.\s]*',qn):
        return '¡Hola! Puedo consultar ingresos, mensualidades, atrasos, saldos y niveles MPRH por alcaldía, comparar zonas o simular una reestructuración.'
    # Primero resolver seguridad y conocimiento; después extraer entidades territoriales.
    if re.search(r'garant|asegur|certeza|100\s*%', qn) and re.search(r'incumpl|impago|riesgo|mora|pagar|predic', qn):
        return 'No. SIGERH no puede garantizar que una persona pagará o dejará de pagar. Sus modelos utilizan datos sintéticos y puntuaciones experimentales no calibradas como probabilidades reales. Se requiere revisión humana y evidencia de una cartera real.'
    conceptual = bool(re.search(r'beneficio|desventaja|ventaja|pros y contras|conviene|que implica|que pasa si|que significa|que es|como funciona|consecuencia', qn))
    if conceptual and re.search(r'ampli|alarg|extend|aument|prolong|mas tiempo', qn) and re.search(r'plazo|credito|hipoteca|tiempo', qn):
        return '**Beneficios:** ampliar el plazo puede reducir la mensualidad y liberar ingreso familiar. **Desventajas:** puede aumentar los intereses totales y prolongar el endeudamiento. Depende de la tasa y del contrato. Podemos comparar cuotas y costo total con saldo, tasa anual y plazo restante en meses.'
    if conceptual and re.search(r'condonacion|quita', qn):
        return 'Una condonación parcial reduce el saldo adeudado y puede disminuir la cuota y los intereses futuros. Requiere autorización institucional y condiciones de elegibilidad; no es un derecho automático. SIGERH permite simularla bajo tasa fija.'
    if conceptual and re.search(r'conversion|convertir|pasar', qn) and re.search(r'pesos|uma', qn):
        return 'Convertir un crédito indexado a pesos puede reducir la exposición a futuras actualizaciones de la unidad, según el contrato. Deben compararse tasa, plazo, saldo, comisiones y costo total; no garantiza un ahorro.'
    if re.search(r'problemas|dificultad|dificultades|batallan|no pueden|les cuesta', qn) and re.search(r'pagar|pago|hipoteca|mensualidad', qn) and re.search(r'zonas|alcaldias|donde|lugares|territor', qn):
        qn += ' ranking atraso'
    alcs=[a for a in cartera.alcaldia.dropna().unique() if re.search(r'\b'+re.escape(norm(a))+r'\b',qn)]
    # Detectar entidades aproximadas solo en segmentos territoriales explícitos.
    correccion = ''
    if not alcs:
        candidato = re.search(r'\b(?:en|alcaldia de|alcaldia)\s+([a-z]+(?:\s+[a-z]+){0,4})', qn)
        if candidato:
            tokens = candidato.group(1).split()
            opciones = []
            for a in cartera.alcaldia.dropna().unique():
                nombre = norm(a)
                for k in range(1, len(tokens)+1):
                    fragmento = ' '.join(tokens[:k])
                    if len(fragmento)>=5:
                        opciones.append((SequenceMatcher(None, fragmento, nombre).ratio(), a, fragmento))
            opciones.sort(reverse=True)
            if opciones and opciones[0][0]>=.84:
                mejor, a, fragmento = opciones[0]
                segundo = max((v for v,b,f in opciones if b!=a),default=0)
                if mejor-segundo>=.08:
                    alcs=[a]; correccion=f'Interpreté «{fragmento}» como **{a}**.\n\n'
            if not alcs and re.search(r'\b(en|alcaldia de)\s+[a-z]+',qn) and not re.search(r'\b(en (pesos|mexico|general|promedio|total|la cartera|toda|las alcaldias|el ultimo|mi credito|que alcaldia|donde|que zonas|que alcaldias|que lugares|incumplimiento|mora|atraso|riesgo))\b',qn):
                if re.search(r'creditos|atras|moros|ingreso|saldo|mensualidad|mprh|incumplimiento',qn):
                    return 'No pude identificar la alcaldía. ¿Puedes escribir su nombre completo? No usaré la cartera general sin confirmación.'
    if re.search(r'\b(clima|temperatura|pronostico meteorologico|futbol|receta|horoscopo)\b',qn):
        return 'Estoy especializado en análisis hipotecario de SIGERH. No puedo responder esa consulta fuera de mi ámbito.'
    if re.search(r'\buma\b',qn) and re.search(r'salario minimo|sueldo minimo',qn):
        return 'El **salario mínimo** es la remuneración mínima legal por el trabajo. La **UMA** es una unidad de referencia económica actualizada anualmente por INEGI. No son equivalentes ni crecen necesariamente al mismo ritmo. En créditos indexados a UMA, el saldo y los pagos en pesos pueden variar según el contrato; el ingreso familiar no necesariamente aumenta en la misma proporción. SIGERH permite comparar ambas referencias, pero no pronostica la indexación contractual.'
    follow=bool(re.match(r'^[¿\s]*(y\b|tambien\b|ahora\b)',qn))
    general=bool(re.search(r'\b(toda la cartera|general|todas las alcaldias|ciudad de mexico)\b',qn))
    if not alcs and follow and not general: alcs=ctx.get('alcs',[])
    if general: alcs=[]
    def num(p):
        m=re.search(r'\b(?:'+p+r')\s*(?:de |es |a |: )?\s*\$?([\d,]+(?:\.\d+)?)',qn)
        return float(m.group(1).replace(',','')) if m else None
    def money(x): return f'${x:,.2f} MXN'
    if re.search(r'\b(no se|olvida|reinicia)\b',qn) and 'contexto' in qn:
        ctx.clear(); return 'Contexto reiniciado.'
    i=num('gano|ingreso(?: mensual)?|sueldo'); p=num('pago(?: mensual)?|mensualidad')
    if i is not None or p is not None:
        if i is not None: ctx['ingreso']=i
        if p is not None: ctx['pago']=p
        i,p=ctx.get('ingreso'),ctx.get('pago')
        if i and i>0 and p is not None:
            return f'Carga hipotecaria hipotética: **{100*p/i:.2f}%**. Ingreso restante antes de otros gastos: {money(i-p)}. No es una probabilidad de incumplimiento.'
        return 'Indica ambos valores: ingreso mensual positivo y pago mensual en pesos.'
    pars={'saldo':num('saldo'),'tasa':num('tasa(?: anual)?'),'plazo':num('(?<!nuevo )plazo(?: restante)?'),'nuevo':num('nuevo plazo'),'quita':num('condonacion|quita')}
    if any(v is not None for v in pars.values()) or re.search(r'reestructur|condonacion|ampliacion|quita|simulador',qn):
        ctx.update({k:v for k,v in pars.items() if v is not None}); s,t,m=[ctx.get(k) for k in ('saldo','tasa','plazo')]
        if None in (s,t,m): return 'Para simular una cuota fija necesito saldo en pesos, tasa anual (%) y plazo restante en meses. Ejemplo: saldo 500000 tasa 8 plazo 120 nuevo plazo 180 condonación 10.'
        n,k=ctx.get('nuevo',m),ctx.get('quita',0)
        if not (0<=s<=1e12 and 0<=t<=100 and 1<=m<=600 and 1<=n<=600 and m.is_integer() and n.is_integer() and 0<=k<=100): return 'Revisa los valores: saldo no negativo, tasa y quita entre 0 y 100%, plazos enteros de 1 a 600 meses.'
        a,b=cuota(s,t,int(m)),cuota(s*(1-k/100),t,int(n))
        return f'Cuota de referencia: **{money(a)}**. Cuota propuesta: **{money(b)}**. Diferencia mensual: {money(a-b)}. Total futuro: {money(a*m)} frente a {money(b*n)}. Simulación de tasa fija sin seguros, comisiones ni indexación; no es una oferta.'
    rules=[('uma',r'\buma\b|unidad de medida'),('metricas',r'\b(auc|recall|precision|f1|random forest|regresion|exactitud)\b'),('riesgo',r'mprh|riesgo alto|nivel alto'),('incumplimiento',r'incumplimiento|impago'),('atraso',r'atras|moros|\bmora\b'),('carga',r'carga|esfuerzo de pago'),('ingreso',r'ingreso|sueldo|salario|ganan'),('pago',r'pago|mensualidad|cuota'),('saldo',r'saldo|deuda|deben'),('cantidad',r'cuantos|cantidad|numero de|total de creditos')]
    term=next((k for k,p in rules if re.search(p,qn)),None)
    if term is None and (follow or alcs): term=ctx.get('term')
    if term is None: term=detectar_intencion(qn)
    if term=='uma': return 'La UMA es una referencia económica determinada anualmente por INEGI. En créditos indexados, los pagos y saldos en pesos pueden variar según el contrato. SIGERH no pronostica la indexación contractual.'
    if term=='metricas': return 'AUC-ROC mide discriminación; recall, positivos detectados; precisión, alertas correctas; F1 combina precisión y recall. Las puntuaciones de SIGERH son experimentales y no probabilidades reales calibradas.'
    if term=='reestructura': return 'Podemos simular ampliación de plazo y condonación. Indica saldo en pesos, tasa anual y plazo restante en meses.'
    if term not in ('cantidad','ingreso','pago','saldo','carga','atraso','incumplimiento','riesgo'): return 'No identifiqué el indicador con suficiente claridad. ¿Quieres consultar cantidad de créditos, ingreso, mensualidad, saldo, carga, atraso o nivel alto MPRH? Puedes indicar una alcaldía.'
    if re.search(r'\b(que es|que significa|define)\b',qn):
        defs={'carga':'Carga hipotecaria: pago mensual dividido entre ingreso mensual, por 100.','atraso':'Atraso registrado: crédito con meses de atraso mayores a cero.','riesgo':'Nivel alto MPRH: clasificación experimental basada en percentiles de validación.','incumplimiento':'Incumplimiento: falta de cumplimiento de obligaciones contractuales. La etiqueta de SIGERH es sintética.'}
        if term in defs:return defs[term]
    mode='promedio' if re.search(r'promedio|media\b',qn) else 'total' if term=='saldo' and 'total' in qn else 'mediana' if 'mediana' in qn else ctx.get('mode','mediana') if follow else 'mediana'
    if mode=='total' and term!='saldo':mode='mediana'
    ranking=bool(re.search(r'ranking|mayor|menor|mas alto|mas bajo|mas problemas|orden|\btop\b|concentra|por alcaldia|distribucion territorial',qn))
    if ranking and not alcs: alcs=list(cartera.alcaldia.dropna().unique())
    ctx.update(term=term,alcs=alcs if not ranking else [],mode=mode)
    results=[]
    for a in alcs or [None]:
        v=cartera if a is None else cartera[cartera.alcaldia.eq(a)]; name=a or 'Cartera completa'
        if term=='riesgo':
            w=d if a is None else d[d.alcaldia.eq(a)]; n=len(w); val=100*w.nivel_experimental.eq('Alto').mean() if n else None
        elif term=='cantidad': n=len(v); val=n
        else:
            col={'ingreso':'ingreso_mensual_mxn','pago':'pago_mensual_mxn','saldo':'saldo_actual_mxn','carga':'carga_pago_pct','atraso':'meses_atraso','incumplimiento':'incumplimiento'}[term]
            x=pd.to_numeric(v[col],errors='coerce').dropna(); n=len(x)
            val=(100*x.gt(0).mean() if term=='atraso' else 100*x.mean() if term=='incumplimiento' else x.mean() if mode=='promedio' else x.sum() if mode=='total' else x.median()) if n else None
        results.append((name,val,n))
    if ranking: results.sort(key=lambda r:r[1] if r[1] is not None else float('-inf'),reverse=True); results=[r for r in results if r[1] is not None]; results=results[::-1] if re.search(r'menor|mas bajo',qn) else results; results=results[:5]
    lines=[]
    for name,val,n in results:
        fmt='Sin datos válidos' if val is None else f'{val:,.0f} créditos' if term=='cantidad' else f'{val:.2f}%' if term in ('riesgo','atraso','incumplimiento','carga') else money(val)
        lines.append(f'**{name}:** {fmt} (n={n:,}).')
    label={'riesgo':'Proporción de nivel alto MPRH','atraso':'Proporción con atraso registrado','incumplimiento':'Frecuencia de etiqueta original de incumplimiento','cantidad':'Cantidad de créditos'}.get(term,f'{term.capitalize()} ({mode})')
    source=f'MPRH {escenario}/{conjunto}, filtros laterales activos.' if term=='riesgo' else 'Cartera sintética completa, cortes disponibles; no es un pronóstico.'
    intro = ''
    if ranking and results:
        nombre, valor, _ = results[0]
        extremo = 'menor' if re.search(r'menor|mas bajo',qn) else 'mayor'
        intro = f'**{nombre}** presenta el {extremo} valor del indicador entre las alcaldías consultadas.\n\n'
    if not lines: lines=['No hay registros válidos para esta consulta.']
    return correccion+intro+f'**{label}**\n\n'+'\n\n'.join(lines)+f'\n\nFuente: {source}' 

def chatbot(cartera,d,escenario,conjunto):
    st.header('SIGERH IA — asistente hipotecario')
    st.caption('Asistente de PLN híbrido (reglas y TF-IDF), sin API. Datos sintéticos; no es asesoría financiera. Las consultas MPRH respetan filtros activos.')
    h=st.session_state.setdefault('ia_chat',[])
    ctx=st.session_state.setdefault('ia_context_v13',{})
    if st.button('Limpiar conversación',key='chat_v11_clear'):
        h.clear(); ctx.clear(); st.rerun()
    for rol,msg in h:
        with st.chat_message(rol): st.write(msg)
    # En un contenedor, el campo no se fija al pie oscuro de Streamlit.
    with st.container():
        q=st.chat_input('Ej. Compara ingreso promedio en Iztapalapa y Coyoacán',key='chat_v11_input')
    if q:
        r=respuesta(q,cartera,d,escenario,conjunto,ctx); h.extend([('user',q),('assistant',r)])
        st.rerun()

def simulador():
    import plotly.graph_objects as go
    st.header('Simulador financiero hipotecario')
    st.caption('Explora cómo cambiarían tus pagos al modificar las condiciones de tu crédito.')
    actual, propuesta = st.columns(2)
    with actual:
        st.subheader('Crédito actual')
        unidad = st.radio('Unidad del saldo', ['MXN', 'UMA'], horizontal=True, key='sim_unidad')
        saldo = st.number_input('Saldo pendiente', min_value=0., value=500000. if unidad == 'MXN' else 150., key='sim_saldo_'+unidad)
        if unidad == 'UMA':
            saldo *= st.number_input('Valor contractual de la UMA en pesos (misma periodicidad)', min_value=0.01, value=3000.)
        tasa = st.number_input('Tasa anual nominal actual (%)', 0., 100., 8.)
        meses = st.number_input('Plazo restante (meses)', 1, 600, 120)
        ingreso = st.number_input('Ingreso mensual (MXN)', min_value=1., value=15000.)
    with propuesta:
        st.subheader('Propuesta de reestructuración')
        nueva = st.number_input('Nueva tasa anual nominal (%)', 0., 100., 8.)
        plazo = st.number_input('Nuevo plazo (meses)', 1, 600, 180)
        quita = st.slider('Condonación hipotética (%)', 0, 100, 0)
        capital = saldo * (1-quita/100)
        st.write(f'**Saldo después de la condonación:** ${capital:,.2f} MXN')
    a, b = cuota(saldo, tasa, meses), cuota(capital, nueva, plazo)
    ahorro, total_a, total_b = a-b, a*meses, b*plazo
    diferencia = total_b-total_a
    def mx(v):
        return f'${v:,.2f}'
    st.divider()
    st.subheader('Resultado de tu simulación')
    if unidad == 'UMA':
        st.caption('La referencia actual se expresa en pesos al valor contractual ingresado; no proyecta futuras actualizaciones de UMA.')
    fig = go.Figure(go.Bar(y=['Actual (referencia)', 'Propuesta'], x=[a,b], orientation='h', marker_color=['#760E30','#245B43'], text=[mx(a),mx(b)], textposition='outside', cliponaxis=False, hovertemplate='%{y}: $%{x:,.2f} MXN<extra></extra>'))
    fig.update_layout(template='plotly_white', height=185, margin=dict(l=8,r=25,t=8,b=8), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#29252A',size=14), showlegend=False, bargap=.48, yaxis=dict(autorange='reversed',automargin=True), xaxis=dict(range=[0,max(a,b,1)*1.45],visible=False))
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar':False}, key='sim_compacto_pago')
    if abs(ahorro) < .005:
        st.markdown('**La mensualidad no cambia.**')
    else:
        etiqueta = 'Ahorro mensual' if ahorro > 0 else 'Aumento mensual'
        porcentaje = f' ({abs(ahorro)/a:.2%})' if a > 0 else ''
        st.markdown(f'**{etiqueta}: {mx(abs(ahorro))} MXN{porcentaje}**')
    st.markdown('**Comparación de resultados**')
    tabla = pd.DataFrame([
        ['Plazo restante', f'{meses} meses', f'{plazo} meses'],
        ['Carga hipotecaria', f'{100*a/ingreso:.2f}%', f'{100*b/ingreso:.2f}%'],
        ['Ingreso restante mensual', mx(ingreso-a), mx(ingreso-b)],
        ['Intereses futuros', mx(total_a-saldo), mx(total_b-capital)],
        ['Costo total futuro', mx(total_a), mx(total_b)],
    ], columns=['Concepto','Actual (referencia)','Propuesta'])
    st.table(tabla.set_index('Concepto'))
    st.caption('Importes en MXN. El ingreso restante no descuenta otros gastos familiares.')
    st.markdown('**¿Qué significa este resultado?**')
    pago_texto = f'Dispondrías de {mx(ahorro)} adicionales al mes antes de otros gastos.' if ahorro > .005 else f'Destinarías {mx(-ahorro)} adicionales al pago mensual.' if ahorro < -.005 else 'Tu mensualidad permanecería igual.'
    costo_texto = f'El costo futuro aumentaría {mx(diferencia)}.' if diferencia > .005 else f'El costo futuro disminuiría {mx(-diferencia)}.' if diferencia < -.005 else 'El costo futuro permanecería igual.'
    plazo_texto = f' El plazo se prolongaría {plazo-meses} meses.' if plazo > meses else f' El plazo se reduciría {meses-plazo} meses.' if plazo < meses else ''
    st.write(pago_texto+' '+costo_texto+plazo_texto)
    if b > ingreso:
        st.warning('La mensualidad propuesta supera el ingreso mensual declarado.')
    st.caption('Simulación hipotética de tasa fija, sin seguros, comisiones ni indexación futura. La condonación requiere autorización institucional. No constituye una oferta ni asesoría financiera.')
