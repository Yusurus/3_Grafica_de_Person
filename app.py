import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
from flask import Flask, render_template, request, send_file

app = Flask(__name__)

# Configuración de carpeta estática
STATIC_FOLDER = os.path.join(os.getcwd(), 'static')
if not os.path.exists(STATIC_FOLDER):
    os.makedirs(STATIC_FOLDER)

def procesar_archivos(file_trib, file_cont):
    # --- 1. Procesar Tributos (Monto) ---
    df_rev = pd.read_excel(file_trib, header=2)
    col_names = list(df_rev.columns)
    col_names[0], col_names[1] = 'Mes', 'Anio'
    df_rev.columns = col_names
    
    # Melt
    vars_reg = [c for c in df_rev.columns if c not in ['Mes', 'Anio'] and 'Unnamed' not in str(c)]
    df_rev_long = df_rev.melt(id_vars=['Mes', 'Anio'], value_vars=vars_reg, var_name='Region', value_name='Monto_Recaudado')
    
    mes_map = {'ENERO':1, 'FEBRERO':2, 'MARZO':3, 'ABRIL':4, 'MAYO':5, 'JUNIO':6,
               'JULIO':7, 'AGOSTO':8, 'SETIEMBRE':9, 'SEPTIEMBRE':9, 'OCTUBRE':10, 'NOVIEMBRE':11, 'DICIEMBRE':12}
    df_rev_long['Mes_Num'] = df_rev_long['Mes'].astype(str).str.strip().str.upper().map(mes_map)
    df_rev_long['Region'] = df_rev_long['Region'].astype(str).str.strip().str.upper()
    df_rev_long['Anio'] = pd.to_numeric(df_rev_long['Anio'], errors='coerce')

    # --- 2. Procesar Contribuyentes (Cantidad) ---
    df_tax_raw = pd.read_excel(file_cont, header=None)
    years = df_tax_raw.iloc[0, :].ffill()
    months = df_tax_raw.iloc[1, :]
    new_cols = ["Region" if i==0 else f"{years[i]}|{months[i]}" if pd.notna(years[i]) else f"Ign_{i}" for i in range(len(years))]
    df_tax_raw.columns = new_cols
    df_tax = df_tax_raw.iloc[2:].copy()
    
    val_cols = [c for c in df_tax.columns if "|" in c]
    df_tax_long = df_tax.melt(id_vars=['Region'], value_vars=val_cols, var_name='Anio_Mes', value_name='Contribuyentes')
    df_tax_long[['Anio', 'Mes_Raw']] = df_tax_long['Anio_Mes'].str.split('|', expand=True)
    
    def clean_m(m):
        if not isinstance(m, str): return None
        mapping = {'ene':1,'feb':2,'mar':3,'abr':4,'may':5,'jun':6,'jul':7,'ago':8,'sep':9,'oct':10,'nov':11,'dic':12}
        return mapping.get(m.strip().lower()[:3])
        
    df_tax_long['Mes_Num'] = df_tax_long['Mes_Raw'].apply(clean_m)
    df_tax_long['Region'] = df_tax_long['Region'].astype(str).str.strip().str.upper()
    df_tax_long['Anio'] = pd.to_numeric(df_tax_long['Anio'], errors='coerce')

    # --- 3. Unir (Base Maestra) ---
    df_maestra = pd.merge(df_rev_long, df_tax_long, on=['Anio', 'Mes_Num', 'Region'], how='inner')
    df_maestra['Monto_Recaudado'] = pd.to_numeric(df_maestra['Monto_Recaudado'], errors='coerce')
    df_maestra['Contribuyentes'] = pd.to_numeric(df_maestra['Contribuyentes'], errors='coerce')
    return df_maestra.dropna(subset=['Monto_Recaudado', 'Contribuyentes'])

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            df = procesar_archivos(request.files['file_tributos'], request.files['file_contrib'])
            
            if len(df) < 2: return "Error: Datos insuficientes."
            
            # Cálculo Estadístico
            r, p = stats.pearsonr(df['Contribuyentes'], df['Monto_Recaudado'])
            
            # --- TABLA RESUMEN POR AÑOS ---
            resumen = df.groupby('Anio')[['Contribuyentes', 'Monto_Recaudado']].mean().reset_index()
            resumen.columns = ['Año', 'Promedio Empresas', 'Promedio Recaudación']
            resumen = resumen.round(2)
            
            # Guardar Excel del Resumen (NUEVO)
            resumen_path = os.path.join(STATIC_FOLDER, 'resumen_anual.xlsx')
            resumen.to_excel(resumen_path, index=False)
            
            # Convertir a HTML para mostrar en pantalla
            tabla_html = resumen.to_html(classes='table table-striped', index=False, border=0)

            # --- GRÁFICO ---
            plt.figure(figsize=(12, 7))
            sns.set_theme(style="whitegrid")
            sns.regplot(data=df, x='Contribuyentes', y='Monto_Recaudado',
                        scatter_kws={'alpha':0.4, 'color': '#2E86C1', 's': 30},
                        line_kws={'color': '#E74C3C', 'linewidth': 2, 'label': f'Tendencia (r={r:.2f})'})
            
            plt.title('Relación: Número de Empresas vs. Recaudación Tributaria', fontsize=16, pad=20)
            plt.xlabel('Número de Contribuyentes Inscritos', fontsize=12)
            plt.ylabel('Monto Recaudado (Millones)', fontsize=12)
            plt.legend(fontsize=12)
            plt.text(0.05, 0.95, f'Pearson r: {r:.4f}\nP-value: {p:.2e}', 
                     transform=plt.gca().transAxes, fontsize=12,
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            plot_path = os.path.join(STATIC_FOLDER, 'grafico.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            # Guardar Base Maestra Completa
            df.to_excel(os.path.join(STATIC_FOLDER, 'base_maestra.xlsx'), index=False)

            return render_template('result.html', 
                                   r_val=round(r, 4), 
                                   p_val="{:.2e}".format(p),
                                   tabla_resumen=tabla_html,
                                   count=len(df))

        except Exception as e:
            return f"Error: {str(e)}"

    return render_template('index.html')

# --- RUTAS DE DESCARGA ---

@app.route('/download/excel_master')
def download_excel_master():
    return send_file(os.path.join(STATIC_FOLDER, 'base_maestra.xlsx'), as_attachment=True)

@app.route('/download/excel_summary')
def download_excel_summary():
    # Esta es la nueva ruta para bajar la tabla pequeña
    return send_file(os.path.join(STATIC_FOLDER, 'resumen_anual.xlsx'), as_attachment=True)

@app.route('/download/png')
def download_png():
    return send_file(os.path.join(STATIC_FOLDER, 'grafico.png'), as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)