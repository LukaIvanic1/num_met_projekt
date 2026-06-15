import os
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize

putanja_slucaja = "./cres_flow_fields"
foam_datoteka = os.path.join(putanja_slucaja, "foam.foam")

if not os.path.exists(foam_datoteka):
    with open(foam_datoteka, 'w') as f:
        pass

citac = pv.OpenFOAMReader(foam_datoteka)
vremena = citac.time_values
print(f" --- Pronađeno {len(vremena)} vremenskih koraka. ---")

citac.enable_cell_array('U')

citac.set_active_time_value(vremena[0])
pocetna_mreza = citac.read()["internalMesh"]
granice = pocetna_mreza.bounds
z_povrsina = pocetna_mreza.points[0, 2]

np.random.seed(42)
x_centar = (granice[0] + granice[1]) / 2
y_centar = (granice[2] + granice[3]) / 2
sirina = (granice[1] - granice[0]) * 0.06

p_x = np.random.uniform(x_centar - sirina, x_centar + sirina, 100)
p_y = np.random.uniform(y_centar - sirina, y_centar + sirina, 100)
cestice = np.column_stack((p_x, p_y))

nx, ny = 25, 25
x_mreza = np.linspace(granice[0], granice[1], nx)
y_mreza = np.linspace(granice[2], granice[3], ny)
xx, yy = np.meshgrid(x_mreza, y_mreza)
mreza_pozadina = np.column_stack((xx.ravel(), yy.ravel()))


def izracunaj_brzinu_cestica(pozicije_2d, t_trenutno, t_prethodno, t_iduce, mreza_prethodna, mreza_iduca, z_koordinata=0.0):
    vremenski_korak = t_iduce - t_prethodno
    faktor_vremena = (t_trenutno - t_prethodno) / vremenski_korak if vremenski_korak > 0 else 0.0

    broj_cestica = len(pozicije_2d)
    tocke_3d = np.zeros((broj_cestica, 3))
    tocke_3d[:, :2] = pozicije_2d
    tocke_3d[:, 2] = z_koordinata

    cestice_poly = pv.PolyData(tocke_3d)
    uzorkovano_prethodno = cestice_poly.sample(mreza_prethodna)
    uzorkovano_iduce = cestice_poly.sample(mreza_iduca)

    brzina_prethodna = uzorkovano_prethodno.point_data['U'][:, :2]
    brzina_iduca = uzorkovano_iduce.point_data['U'][:, :2]

    brzina_interpolirana = (1 - faktor_vremena) * brzina_prethodna + faktor_vremena * brzina_iduca
    return np.nan_to_num(brzina_interpolirana)


dt = 20.0  
putanje = [cestice.copy()]
brzine_za_boje = []  
vremenske_tocke = [vremena[0]]

mreza_k = None
mreza_kp1 = None

counter = 1
for i in range(len(vremena) - 1):
    t_k = vremena[i]
    t_kp1 = vremena[i+1]
    print(f" --- Simulacija u tijeku:\t{counter}/{len(vremena)} ---")
    counter += 1
    citac.set_active_time_value(t_k)
    mreza_k = citac.read()["internalMesh"]
    
    citac.set_active_time_value(t_kp1)
    mreza_kp1 = citac.read()["internalMesh"]
    
    t_trenutno = t_k
    while t_trenutno < t_kp1:
        k1 = izracunaj_brzinu_cestica(cestice, t_trenutno, t_k, t_kp1, mreza_k, mreza_kp1, z_koordinata=z_povrsina)
        k2 = izracunaj_brzinu_cestica(cestice + 0.5 * dt * k1, t_trenutno + 0.5 * dt, t_k, t_kp1, mreza_k, mreza_kp1, z_koordinata=z_povrsina)
        k3 = izracunaj_brzinu_cestica(cestice + 0.5 * dt * k2, t_trenutno + 0.5 * dt, t_k, t_kp1, mreza_k, mreza_kp1, z_koordinata=z_povrsina)
        k4 = izracunaj_brzinu_cestica(cestice + dt * k3, t_trenutno + dt, t_k, t_kp1, mreza_k, mreza_kp1, z_koordinata=z_povrsina)
        
        cestice += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        
        putanje.append(cestice.copy())
        brzine_za_boje.append(np.linalg.norm(k1, axis=1))
        t_trenutno += dt
        vremenske_tocke.append(t_trenutno)

putanje = np.array(putanje)
brzine_za_boje = np.array(brzine_za_boje)
obala = pocetna_mreza.extract_surface().points[:, :2]

print(f"\n --- Vremenska domena simulacije je od {int(vremena[0])}s do {int(vremena[-1])}s. ---")

while True:
    try:
        odabrano_vrijeme = float(input("Unesite sekundu za koju želite generirati PNG prikaz: "))
        if vremena[0] <= odabrano_vrijeme <= vremena[-1]:
            break
        print(f" --- Uneseno vrijeme mora biti unutar domene [{int(vremena[0])}, {int(vremena[-1])}]. ---")
    except ValueError:
        print("Unesite ispravan broj.")

print(f" --- Priprema se statički prikaz za t = {odabrano_vrijeme} s, može potrajati ---")

t_k_stat, t_kp1_stat = vremena[0], vremena[1]
for j in range(len(vremena) - 1):
    if vremena[j] <= odabrano_vrijeme <= vremena[j+1]:
        t_k_stat = vremena[j]
        t_kp1_stat = vremena[j+1]
        break

citac.set_active_time_value(t_k_stat)
mreza_k_stat = citac.read()["internalMesh"]
citac.set_active_time_value(t_kp1_stat)
mreza_kp1_stat = citac.read()["internalMesh"]

brzine_stat = izracunaj_brzinu_cestica(mreza_pozadina, odabrano_vrijeme, t_k_stat, t_kp1_stat, mreza_k_stat, mreza_kp1_stat, z_koordinata=z_povrsina)
v_mag_stat = np.linalg.norm(brzine_stat, axis=1)

indeks_vremena = (np.abs(np.array(vremenske_tocke) - odabrano_vrijeme)).argmin()
pozicije_cestica_stat = putanje[indeks_vremena]

fig_stat, ax_stat = plt.subplots(figsize=(8, 9))
ax_stat.scatter(obala[:, 0], obala[:, 1], c='dimgrey', s=0.3, alpha=0.3, label='Obala Cresa')

norma_boja = Normalize(vmin=0, vmax=np.max(brzine_za_boje)*0.8)
quiver_stat = ax_stat.quiver(mreza_pozadina[:, 0], mreza_pozadina[:, 1], 
                             brzine_stat[:, 0], brzine_stat[:, 1], 
                             v_mag_stat, cmap='viridis', norm=norma_boja, alpha=0.6, scale=15)

ax_stat.scatter(pozicije_cestica_stat[:, 0], pozicije_cestica_stat[:, 1], 
                c='red', s=15, edgecolor='black', lw=0.5, zorder=5, label=f'Položaj bova u t={int(odabrano_vrijeme)}s')

ax_stat.set_title(f"Strujno polje i položaj čestica (t={int(odabrano_vrijeme)}s)", fontsize=12, fontweight='bold')
ax_stat.set_xlabel("X koordinata [m]")
ax_stat.set_ylabel("Y koordinata [m]")
ax_stat.axis('equal')
ax_stat.grid(True, linestyle='--', alpha=0.3)
ax_stat.legend(loc='upper right')

cbar_stat = fig_stat.colorbar(quiver_stat, ax=ax_stat, orientation='horizontal', pad=0.08, shrink=0.7)
cbar_stat.set_label('Brzina strujanja mora [m/s]')

ime_slike = f"strujno_polje_t_{int(odabrano_vrijeme)}s.png"
plt.savefig(ime_slike, dpi=200)
plt.close()
print(f"Spremljeno kao {ime_slike}")


print("\n --- Kreće generiranje GIF animacije advekcije, to može potrajati i do nekoliko minuta ---")

fig, ax = plt.subplots(figsize=(8, 9))
ax.scatter(obala[:, 0], obala[:, 1], c='dimgrey', s=0.3, alpha=0.3)

brzine_inicijalno = izracunaj_brzinu_cestica(mreza_pozadina, vremena[0], vremena[0], vremena[1], mreza_k, mreza_kp1, z_koordinata=z_povrsina)
v_mag_inicijalno = np.linalg.norm(brzine_inicijalno, axis=1)

quiver_polje = ax.quiver(mreza_pozadina[:, 0], mreza_pozadina[:, 1], 
                         brzine_inicijalno[:, 0], brzine_inicijalno[:, 1], 
                         v_mag_inicijalno, cmap='viridis', norm=norma_boja, alpha=0.6, scale=15)

cbar = fig.colorbar(quiver_polje, ax=ax, orientation='horizontal', pad=0.08, shrink=0.7)
cbar.set_label('Brzina strujanja mora i čestica [m/s]', fontsize=10)

tocke_cestica = ax.scatter(putanje[0, :, 0], putanje[0, :, 1], 
                           c=brzine_za_boje[0], cmap='plasma', norm=norma_boja, s=12, edgecolor='black', lw=0.3, zorder=4)

ax.set_title("Simulacija advekcije", fontsize=12, fontweight='bold')
ax.set_xlabel("X koordinata [m]")
ax.set_ylabel("Y koordinata [m]")
ax.axis('equal')
ax.grid(True, linestyle='--', alpha=0.3)

trenutni_interval_idx = [-1] 
aktivna_mreza_k = [mreza_k]
aktivna_mreza_kp1 = [mreza_kp1]


def osvjezi_aktivne_mreze(t_trenutno):
    for j in range(len(vremena) - 1):
        if vremena[j] <= t_trenutno <= vremena[j+1]:
            if trenutni_interval_idx[0] != j:
                citac.set_active_time_value(vremena[j])
                aktivna_mreza_k[0] = citac.read()["internalMesh"]
                citac.set_active_time_value(vremena[j+1])
                aktivna_mreza_kp1[0] = citac.read()["internalMesh"]
                trenutni_interval_idx[0] = j
            return vremena[j], vremena[j+1], aktivna_mreza_k[0], aktivna_mreza_kp1[0]
            
    return vremena[-2], vremena[-1], aktivna_mreza_k[0], aktivna_mreza_kp1[0]


def update(frame):
    t_trenutno = vremenske_tocke[frame]
    
    t_k, t_kp1, m_k, m_kp1 = osvjezi_aktivne_mreze(t_trenutno)
    v_mreze = izracunaj_brzinu_cestica(mreza_pozadina, t_trenutno, t_k, t_kp1, m_k, m_kp1, z_koordinata=z_povrsina)
    v_mreze_mag = np.linalg.norm(v_mreze, axis=1)
    
    quiver_polje.set_UVC(v_mreze[:, 0], v_mreze[:, 1], v_mreze_mag)
    tocke_cestica.set_offsets(putanje[frame])
    tocke_cestica.set_array(brzine_za_boje[frame])
    
    return quiver_polje, tocke_cestica


korak_framea = 6
okviri = range(0, len(putanje) - 1, korak_framea)

ani = FuncAnimation(fig, update, frames=okviri, blit=False)
ani.save('advekcija_cres.gif', writer='pillow', fps=15)
print(" --- GIF kreiran sa nazivom advekcija_cres.gif ---")

plt.show()