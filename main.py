import numpy as np
import pandas as pd
import requests
from astropy.timeseries import LombScargle
import matplotlib.pyplot as plt
from urllib.parse import quote


# ============================================================================
# 1) FUNCIÓN PARA CONSULTAR LA API DEL EXOPLANET ARCHIVE
# ============================================================================
 
def get_archive(query):
    """
    Envía una consulta TAP al NASA Exoplanet Archive y devuelve un DataFrame.
    """
    base = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

    # Limpia espacios innecesarios y codifica correctamente el query
    query_clean = " ".join(query.split())
    encoded_query = quote(query_clean)

    url = f"{base}?query={encoded_query}&format=csv"
    return pd.read_csv(url)



# ============================================================================
# 2) DESCARGA DE PARÁMETROS DEL EXOPLANETA: HD 189733 b
# ============================================================================

query = """
select pl_orbper, pl_rvamp, pl_ratror, pl_bmasse, pl_rade,
       st_mass, st_rad
from pscomppars
where pl_name = 'HD 189733 b'
"""

params = get_archive(query).iloc[0]

P_ref = params['pl_orbper']         # Periodo (días)
K_ref = params['pl_rvamp']          # Semiamplitud RV (m/s)
Rp_Rs_ref = params['pl_ratror']     # Radio planeta / radio estrella
Mp_ref = params['pl_bmasse']        # Masa (M_earth)
Rp_ref = params['pl_rade']          # Radio (R_earth)
M_star = params['st_mass']          # Masa estelar (M_sun)
R_star = params['st_rad']           # Radio estelar (R_sun)

print("\n=== Parámetros descargados desde NASA Exoplanet Archive ===\n")
print(params, "\n")


# ============================================================================
# 3) SIMULACIÓN DE DATOS RV CON RUIDO
# ============================================================================

np.random.seed(42)

t_rv = np.sort(20 * np.random.rand(50))     # 50 observaciones en 20 días
phase = 2 * np.pi * (t_rv / P_ref)

rv = K_ref * np.sin(phase) + np.random.normal(0, 5, len(t_rv))  # ruido 5 m/s


# ============================================================================
# 4) DETECCIÓN DE PERÍODO (LOMB–SCARGLE)
# ============================================================================

freq, power = LombScargle(t_rv, rv).autopower()
P_LS = 1 / freq[np.argmax(power)]

print(f"Periodo recuperado (Lomb–Scargle): {P_LS:.5f} días")
print(f"Periodo real del catálogo:         {P_ref:.5f} días\n")


# ============================================================================
# 5) CÁLCULO CORRECTO DE LA MASA PLANETARIA DESDE RV
# ============================================================================

# Constantes físicas
G = 6.67430e-11             # m^3 kg^-1 s^-2
MSUN = 1.98847e30           # kg
MJUP = 1.89813e27           # kg
MEARTH = 5.97219e24         # kg
DAY = 86400.0               # s

def mp_sin_i_from_rv(K_ms, P_days, Mstar_Msun, ecc=0.0):
    P_s = P_days * DAY
    Mstar_kg = Mstar_Msun * MSUN
    
    factor = (2 * np.pi * G)**(1/3)
    Mp_sin_i_kg = K_ms * (Mstar_kg**(2/3)) * (P_s**(1/3)) / factor * np.sqrt(1 - ecc**2)
    
    return Mp_sin_i_kg, Mp_sin_i_kg / MJUP, Mp_sin_i_kg / MEARTH

Mp_kg, Mp_Mjup, Mp_Mearth = mp_sin_i_from_rv(K_ref, P_LS, M_star)

print(f"M sin(i) estimada: {Mp_Mearth:.1f} M_earth ({Mp_Mjup:.3f} M_jup)")
print(f"Masa reportada:    {Mp_ref:.1f} M_earth\n")


# ============================================================================
# 6) SIMULACIÓN DE CURVA DE LUZ (TRÁNSITO)
# ============================================================================

np.random.seed(3)

t_lc = np.linspace(0, 4 * P_ref, 800)
phase_lc = (t_lc % P_ref) / P_ref

depth = Rp_Rs_ref ** 2
flux = np.ones_like(t_lc)

in_transit = (phase_lc > 0.45) & (phase_lc < 0.55)
flux[in_transit] -= depth
flux += np.random.normal(0, 0.0005, len(flux))


# ============================================================================
# 7) FFT PARA PERIODICIDAD EN LA CURVA DE LUZ
# ============================================================================

freqs = np.fft.rfftfreq(len(t_lc), d=(t_lc[1] - t_lc[0]))
fft_power = np.abs(np.fft.rfft(flux - np.mean(flux))) ** 2

best_freq_fft = freqs[np.argmax(fft_power[1:]) + 1]
P_fft = 1 / best_freq_fft

print(f"Periodo por FFT:  {P_fft:.5f} días")
print(f"Periodo real:     {P_ref:.5f} días\n")


# ============================================================================
# 8) RADIO PLANETARIO DESDE FOTOMETRÍA
# ============================================================================

delta = np.mean(1 - flux[in_transit])
Rp_Rs_calc = np.sqrt(delta)
Rp_calc_Rearth = Rp_Rs_calc * R_star * 109  # R_sun = 109 R_earth

print(f"Radio estimado:    {Rp_calc_Rearth:.2f} R_earth")
print(f"Radio real:        {Rp_ref:.2f} R_earth\n")


# ============================================================================
# 9) GRÁFICOS PARA INFORME
# ============================================================================

plt.figure(figsize=(8, 4))
plt.plot(t_rv, rv, 'o')
plt.xlabel("Tiempo (d)")
plt.ylabel("Velocidad radial (m/s)")
plt.title("Datos RV simulados para HD 189733 b")
plt.grid()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(1/freq, power)
plt.axvline(P_LS, color='red')
plt.xlabel("Periodo (d)")
plt.ylabel("Potencia LS")
plt.title("Lomb–Scargle: detección del período")
plt.grid()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(t_lc, flux, '.', ms=2)
plt.xlabel("Tiempo (d)")
plt.ylabel("Flux normalizado")
plt.title("Curva de luz simulada")
plt.grid()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(1/freqs[1:], fft_power[1:])
plt.axvline(P_fft, color='red')
plt.xlabel("Periodo (d)")
plt.ylabel("Potencia FFT")
plt.title("FFT de la curva de luz")
plt.grid()
plt.show()
