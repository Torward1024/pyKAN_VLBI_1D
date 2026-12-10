import matplotlib.pyplot as plt
import numpy as np


def plot_crest_slice_gaps(case, predictions, noise=10, seed=42):
    """Compare both quadratures to withheld truth on the original radial cuts."""
    from data_preparation import visibility_split_indices
    from uv_gap_validation import noisy_observations, vis, SPLIT_SEED, VALIDATION

    noisy = noisy_observations(case.observed, noise, seed)
    train, valid = visibility_split_indices(noisy, VALIDATION, SPLIT_SEED)
    seen, testing = vis(noisy), vis(case.hidden)

    def fold_for_display(values, frame):
        return np.where(frame.U.to_numpy() < 0, values.conj(), values) * 1000

    seen = fold_for_display(seen, noisy)
    truth, kan, rbf = [fold_for_display(z, case.hidden) for z in
                       (testing, predictions["KAN"], predictions["RBF"])]
    fig, axes = plt.subplots(2, len(case.regions), figsize=(11.2, 5.7), layout="constrained")
    for col, (label, mask) in enumerate(case.regions.items()):
        lo, hi = map(float, label.split("-"))
        for row, component in enumerate(("real", "imag")):
            ax = axes[row, col]
            ax.axvspan(lo, hi, color="#f6eabe", alpha=.64)
            for idx, colour, caption in [(train, "#5f6976", "Обучение"),
                                         (valid, "#b8bec5", "Валидация")]:
                near = idx[noisy.Baseline.to_numpy()[idx] > lo - .04]
                near = near[noisy.Baseline.to_numpy()[near] < hi + .04]
                ax.scatter(noisy.Baseline.iloc[near], getattr(seen, component)[near], s=8,
                           color=colour, label=caption)
            x = case.hidden.Baseline.to_numpy()[mask]
            ax.scatter(x, getattr(truth, component)[mask], s=19, facecolors="none",
                       edgecolors="#151922", linewidths=.7, label="Скрытый эталон")
            ax.scatter(x, getattr(rbf, component)[mask], s=8, color="#158988",
                       alpha=.75, label="RBF")
            ax.scatter(x, getattr(kan, component)[mask], s=12, marker="x", linewidths=.85,
                       color="#c34428", label="KAN")
            ax.set_xlim(lo-.04, hi+.04)
            ax.grid(alpha=.16)
            if col == 0:
                ax.set_ylabel(("Re V" if row == 0 else "Im V") + "  (×10⁻³)")
            if row == 0:
                ax.set_title(f"{lo:.2f}–{hi:.2f} ED  ·  n = {mask.sum()}")
            else:
                ax.set_xlabel("Длина проекции базы, ED")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle(f"CREST · срез 45° · шум {noise}% · seed {seed}\n"
                 "Жёлтым показаны вырезы. Отражённые точки приведены к одной полуплоскости.")
    return fig


def plot_crest_plane_gaps(cases, examples):
    """Coverage, true and predicted real and imaginary visibilities inside the holes."""
    from data_preparation import visibility_split_indices
    from uv_gap_validation import SPLIT_SEED, VALIDATION, UV, vis

    fig, axes = plt.subplots(len(cases), 5, figsize=(14.7, 3.15*len(cases)+.2),
                             layout="constrained", squeeze=False)
    for row, case in zip(axes, cases):
        obs, hidden = case.observed, case.hidden
        tr, _ = visibility_split_indices(obs, VALIDATION, SPLIT_SEED)
        uv, xy = obs.iloc[tr][UV].to_numpy(), hidden[UV].to_numpy()
        truth, predicted = vis(hidden)*1000, examples[case.name]["KAN"]*1000
        if case.name in ("RA_tracks", "RA_annuli"):
            xy, uv = np.vstack([xy, -xy]), np.vstack([uv, -uv])
            truth, predicted = np.r_[truth, truth.conj()], np.r_[predicted, predicted.conj()]
            title = "Треки Радиоастрона" if case.name == "RA_tracks" else "Три скрытых кольца"
            xlim, ylim = (-1, 1), (-1, 1)
        else:
            # Zoom to the positive-u copy of this reflected pair of holes.
            pad = .065
            xlim = (xy[:, 0].min()-pad, xy[:, 0].max()+pad)
            ylim = (xy[:, 1].min()-pad, xy[:, 1].max()+pad)
            title = "Круглый вырез"
        row[0].scatter(*xy.T, s=2, color="#e6a37a", label="Скрыто", rasterized=True)
        row[0].scatter(*uv.T, s=5, color="#244a65", label="Обучение", rasterized=True)
        row[0].legend(loc="upper right", fontsize=7, markerscale=1.7)
        row[0].set_title(title)
        for axes_pair, comp, label in [(row[1:3], "real", "Re"), (row[3:5], "imag", "Im")]:
            bound = max(abs(getattr(truth, comp)).max(), abs(getattr(predicted, comp)).max())
            for ax, values, kind in zip(axes_pair, (truth, predicted), ("Эталон", "KAN")):
                art = ax.scatter(*xy.T, c=getattr(values, comp), s=3, vmin=-bound, vmax=bound,
                                 cmap="RdBu_r", linewidths=0, rasterized=True)
                ax.set_title(f"{kind} · {label}")
            fig.colorbar(art, ax=axes_pair.tolist(), shrink=.66, label="×10⁻³")
        for ax in row:
            ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="u, ED")
        row[0].set_ylabel("v, ED")
    fig.suptitle("CREST · предсказание внутри двумерных дыр · шум 10% · seed 42")
    return fig


def plot_crest_gap_noise(summary, panels):
    """Median error and full range of the three repeated fits in each withheld region."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.25*len(panels), 3.6),
                             squeeze=False, layout="constrained")
    colours = {"KAN": "#c34428", "RBF": "#158988", "linear": "#5f6976"}
    for ax, (case, region, title) in zip(axes[0], panels):
        part = summary[(summary.case == case) & (summary.region == region)]
        for method, colour in colours.items():
            p = part[part.method == method].sort_values("noise_pct")
            ax.fill_between(p.noise_pct, p.minimum, p.maximum, color=colour, alpha=.14)
            ax.plot(p.noise_pct, p["median"], "o-", color=colour, label=method, markersize=4)
        ax.axhline(1, color="black", ls=":", lw=.9)
        ax.set(title=title, xlabel="Шум, %", xticks=[0, 10, 20, 30])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
    axes[0, 0].set_ylabel("Комплексная NRMSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Ошибка внутри дыр · медиана и диапазон по трём seed")
    return fig


def plot_crest_visibility_baseline(case, by_noise, seed=42):
    """Amplitude versus baseline on the four original noise levels, including the hole edges."""
    from data_preparation import visibility_split_indices
    from uv_gap_validation import noisy_observations, vis, VALIDATION, SPLIT_SEED

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), sharex=True, sharey=True, layout="constrained")
    r = case.hidden.Baseline.to_numpy()
    for ax, (level, prediction) in zip(axes.flat, sorted(by_noise.items())):
        noisy = noisy_observations(case.observed, level, seed)
        train, _ = visibility_split_indices(noisy, VALIDATION, SPLIT_SEED)
        train = train[noisy.Baseline.iloc[train].to_numpy() < .92]
        ax.scatter(noisy.Baseline.iloc[train], abs(vis(noisy)[train]), s=8, color="#8c949b",
                   alpha=.65, label="Доступно в обучении")
        for name in case.regions:
            low, high = map(float, name.split("-"))
            ax.axvspan(low, high, color="#f5dd95", alpha=.5, zorder=0)
        ax.scatter(r, abs(vis(case.hidden)), s=20, facecolors="none", edgecolors="#111820",
                   linewidths=.75, label="Скрытый эталон")
        ax.scatter(r, abs(prediction), s=13, color="#ba4128", marker="x", linewidths=.85, label="KAN")
        ax.set(yscale="log", xlim=(.025, .92), title=f"Шум {level}%")
        ax.grid(alpha=.18, which="both")
    for ax in axes[-1]:
        ax.set_xlabel("Длина проекции базы, ED")
    for ax in axes[:, 0]:
        ax.set_ylabel("|V|, единицы CREST")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"Видность CREST от проекции базы · сечение {case.angle:g}° · KAN до 60 шагов · seed {seed}")
    return fig


def plot_native_slice_profile(case, native, rbf, level=10, seed=42):
    """Zoom in on the visibility amplitude at each original gap after the native pyKAN fit."""
    from data_preparation import visibility_split_indices
    from uv_gap_validation import noisy_observations, vis, SPLIT_SEED, VALIDATION

    visible = noisy_observations(case.observed, level, seed)
    train, _ = visibility_split_indices(visible, VALIDATION, SPLIT_SEED)
    measured = visible.iloc[train]
    r, target = case.hidden.Baseline.to_numpy(), vis(case.hidden)
    fig, axes = plt.subplots(1, len(case.regions), figsize=(12, 4.25), layout="constrained")
    for ax, (bounds, mask) in zip(axes, case.regions.items()):
        low, high = map(float, bounds.split("-"))
        near = measured.Baseline.between(low-.035, high+.035)
        ax.axvspan(low, high, color="#f5dd95", alpha=.5, zorder=0)
        ax.scatter(measured.Baseline[near], abs(vis(measured)[near]), s=9, color="#7c8892",
                   alpha=.65, label="Доступно в обучении")
        ax.scatter(r[mask], abs(target[mask]), s=31, facecolors="none", edgecolors="#111820",
                   linewidths=.9, label="Скрытый эталон")
        ax.scatter(r[mask], abs(rbf[mask]), s=9, color="#158988", alpha=.85, label="Сплайн RBF")
        ax.scatter(r[mask], abs(native[mask]), s=19, color="#ba4128", marker="x",
                   linewidths=1., label="KAN, выбор по валидации")
        ax.set(xlabel="Длина проекции базы, ED", yscale="log", xlim=(low-.035, high+.035),
               title=f"{low:.2f}–{high:.2f} ED · {mask.sum()} точек")
        ax.grid(alpha=.15, which="both")
    axes[0].set_ylabel("|V|, единицы CREST")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle(f"CREST · видность в трёх вырезах сечения {case.angle:g}° · шум {level}%\n"
                 f"Штатный L-BFGS pyKAN, до 1 000 шагов · seed {seed}")
    return fig


def plot_full_uv_profile(source, archive):
    """Show amplitudes of matched out-of-fold samples at all radii and in the central region."""
    frame = source.set_index("source_row").loc[archive["source_row"]]
    r = frame.Baseline.to_numpy()
    truth = np.hypot(frame.Re, frame.Im).to_numpy()
    kan = abs(archive["KAN"])
    inside = archive["in_train_hull"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    for ax, upper, title in zip(axes, (r.max(), 1.), ("Весь диапазон баз", "Центральная область")):
        good = inside & (r <= upper)
        bins = np.linspace(0, upper, 65)
        grouped = np.digitize(r, bins[1:-1])
        mid, med_true, med_pred = [], [], []
        for i in np.unique(grouped[good]):
            k = np.flatnonzero(good & (grouped == i))
            take = k[np.linspace(0, len(k)-1, min(30, len(k)), dtype=int)]
            ax.scatter(r[take], truth[take], s=3, color="#445361", alpha=.17)
            ax.scatter(r[take], kan[take], s=3, color="#cf613c", alpha=.16)
            mid.append(np.median(r[k]))
            med_true.append(np.median(truth[k]))
            med_pred.append(np.median(kan[k]))
        ax.plot(mid, med_true, color="#172936", lw=2, label="Скрытый эталон")
        ax.plot(mid, med_pred, color="#bd4829", lw=2, label="KAN")
        ax.set(yscale="log", xlabel="Длина проекции базы, ED", ylabel="|V|, единицы CREST",
               title=title, xlim=(0, upper))
        ax.grid(alpha=.18)
    axes[0].legend()
    fig.suptitle("Вся плоскость CREST · видности в скрытых квадратах · шум 10%\n"
                 "Точки показывают разброс по направлениям. Линии — медианы в одних и тех же интервалах базы.")
    return fig


def plot_local_slice_profiles(source, archive):
    """Inspect the same three gaps across three independently fitted slice directions."""
    from data_preparation import cross_section, select_by_baseline_ranges, visibility_split_indices
    from uv_gap_validation import RANGES, SPLIT_SEED, VALIDATION, noisy_observations, vis

    fig, axes = plt.subplots(3, 3, figsize=(11.7, 7.6), layout="constrained")
    for row, angle in zip(axes, (45, 75, 105)):
        strip = cross_section(source, .01, angle)[0]
        hidden, observed, _ = select_by_baseline_ranges(strip, ranges=RANGES, verbose=False)
        np.testing.assert_array_equal(archive[f"a{angle}_source_row"], hidden.source_row)
        noisy = noisy_observations(observed, 10, 42)
        train, _ = visibility_split_indices(observed, VALIDATION, SPLIT_SEED)
        measured = noisy.iloc[train]
        for ax, (low, high) in zip(row, RANGES):
            mask = hidden.Baseline.between(low, high).to_numpy()
            x = hidden.Baseline.to_numpy()[mask]
            near = measured.Baseline.between(low-.025, high+.025)
            ax.axvspan(low, high, color="#f5dd95", alpha=.45)
            ax.scatter(measured.Baseline[near], abs(vis(measured)[near]), c="#7d8992", s=7,
                       alpha=.55, label="Доступно в обучении")
            ax.scatter(x, abs(vis(hidden)[mask]), s=23, facecolors="none", edgecolors="#172936",
                       linewidths=.85, label="Скрытый эталон")
            ax.scatter(x, abs(archive[f"a{angle}_RBF_local"][mask]), color="#158988", s=8, label="RBF по краям")
            ax.scatter(x, abs(archive[f"a{angle}_KAN_local"][mask]), color="#bd4829", s=14,
                       marker="x", linewidths=.8, label="KAN по краям")
            ax.set(yscale="log", xlim=(low-.025, high+.025))
            ax.grid(alpha=.17)
            if angle == 45:
                ax.set_title(f"{low:.2f}–{high:.2f} ED")
            if angle == 105:
                ax.set_xlabel("Длина проекции базы, ED")
        row[0].set_ylabel(f"{angle}°   |V|, ед. CREST")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Локальная интерполяция амплитуды в трёх сечениях CREST · шум 10% · seed 42")
    return fig


def plot_slice_widths(source, archive):
    """Show amplitude and wrapped phase errors on identical targets as the gap widens."""
    frame = source.set_index("source_row").loc[archive["source_row"]]
    order = np.argsort(frame.Baseline.to_numpy())
    frame = frame.iloc[order]
    r = frame.Baseline.to_numpy()
    truth = frame.Re.to_numpy() + 1j*frame.Im.to_numpy()
    # At 45 degrees U < 0 identifies the opposite ray of this narrow strip.
    sign = np.where(frame.U.to_numpy() < 0, -1, 1)
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.15), sharex=True, sharey="row", layout="constrained")
    for (ax, phase_ax), width in zip(axes.T, (.05, .10, .20)):
        ax.scatter(r, abs(truth), s=26, facecolors="none", edgecolors="#172936", label="Скрытый эталон")
        for method, label, marker, colour in [("RBF_local", "RBF по краям", "o", "#158988"),
                                                ("KAN_local", "KAN по краям", "x", "#bd4829")]:
            z = archive[f"w{width:.2f}_{method}"][order]
            ax.plot(r, abs(z), marker=marker, ms=4, lw=1.1, color=colour, label=label)
            error = sign*np.angle(z*truth.conj(), deg=True)
            phase_ax.plot(r, error, marker=marker, linestyle="none", ms=4.5, color=colour)
        phase_ax.axhline(0, color="#172936", lw=.85)
        phase_ax.set(xlabel="Длина проекции базы, ED", ylim=(-185, 185), yticks=[-180, -90, 0, 90, 180])
        ax.set_title(f"Вырез шириной {width:.2f} ED")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid(alpha=.17)
        phase_ax.grid(alpha=.17)
    axes[0, 0].set_ylabel("|V|, единицы CREST")
    axes[1, 0].set_ylabel("Ошибка фазы, градусы")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Видность в одних и тех же точках вокруг 0,55 ED · сечение 45° · шум 10% · seed 42")
    return fig


def plot_full_uv_grid(source, archive, grid):
    """Compare co-located hidden measurements and the filled regular visibility grid."""
    from matplotlib.colors import LogNorm, ListedColormap
    from matplotlib.patches import Patch
    from uv_gap_validation import vis

    frame = source.set_index("source_row").loc[archive["source_row"]]
    u, v = frame.U.to_numpy(), frame.V.to_numpy()
    axis = grid["u"]
    dx = (axis[1] - axis[0]) / 2
    edges = np.linspace(axis[0]-dx, axis[-1]+dx, len(axis)+1)
    extent = (edges[0], edges[-1]) * 2
    folded_test = (archive["fold"] == 0) & archive["in_train_hull"]
    n = np.histogram2d(v[folded_test], u[folded_test], bins=(edges, edges))[0]

    def rms_map(values):
        power = np.histogram2d(v[folded_test], u[folded_test], bins=(edges, edges),
                               weights=abs(values[folded_test])**2)[0]
        return np.sqrt(np.divide(power, n, out=np.full_like(n, np.nan), where=n > 0))

    footprint = grid["in_source_hull"]
    state = np.where(grid["in_train_hull"], grid["is_hidden_tile"].astype(float), 2.)
    state[~footprint] = np.nan
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.9), layout="constrained")
    colours = ["#50738b", "#edb27b", "#cfcfd1"]
    axes[0].imshow(state, cmap=ListedColormap(colours), vmin=0, vmax=2,
                   extent=extent, origin="lower", interpolation="nearest")
    axes[0].legend(handles=[Patch(color=c, label=t) for c, t in zip(colours, ("Доступные блоки", "Дыры", "Вне опоры"))],
                   loc="lower left", fontsize=7)
    axes[0].set_title("Маска модели №1")
    norm = LogNorm(vmin=1e-12, vmax=max(abs(vis(frame)).max(), 1e-10), clip=True)
    fields = [rms_map(vis(frame)), rms_map(archive["KAN"]), abs(grid["V_KAN"])]
    for ax, field, title in zip(axes[1:], fields,
                                ("|V| · скрытый эталон", "|V| · KAN в тех же точках", "|V| · KAN на всей сетке")):
        art = ax.imshow(field, origin="lower", extent=extent, cmap="magma", norm=norm,
                        interpolation="nearest")
        ax.set_title(title)
    for ax in axes:
        ax.set(xlabel="u, ED", ylabel="v, ED")
    fig.colorbar(art, ax=axes[1:], label="|V|")
    fig.suptitle("Заполнение плоскости видностей CREST · квадраты 0,20 × 0,20 ED")
    return fig

def plot_scatter(x, y, alpha=0.1, size=5, color='blue', 
                 xlabel=None, ylabel=None, title=None, 
                 grid=True, figsize=(13, 5)):
    """
    Create a scatter plot with customizable parameters.
    
    Parameters:
    -----------
    x : pd.Series or array-like
        Data for x-axis
    y : pd.Series or array-like
        Data for y-axis
    alpha : float, default=0.1
        Transparency of points
    size : int or float, default=5
        Size of points
    color : str, default='blue'
        Color of points
    xlabel : str, optional
        Label for x-axis
    ylabel : str, optional
        Label for y-axis
    title : str, optional
        Title of the plot
    grid : bool, default=True
        Whether to show grid
    figsize : tuple, default=(13, 5)
        Figure size (width, height) in inches
    
    Returns:
    --------
    None (displays the plot)
    """
    plt.figure(figsize=figsize)
    plt.scatter(x, y, 
                alpha=alpha, 
                s=size, 
                c=color)
    
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    if title:
        plt.title(title)
    
    if grid:
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_uv_coverage(dataset, alpha_test, delta_test, 
                     amplitude_col='Amplitude', u_col='U', v_col='V',
                     figsize=(13, 6), point_size=3, alpha_val=0.6, 
                     cmap='viridis', selected_color='red'):
    """
    Plot UV-coverage dataset with selection based on cross-section criteria.
    
    Parameters:
    -----------
    dataset : pd.DataFrame
        Input dataset containing UV-coverage and amplitude data
    alpha_test : float
        Rotation angle in degrees for cross-section line
    delta_test : float
        Width parameter for selection (distance to line)
    amplitude_col : str, default='Amplitude'
        Column name for amplitude values
    u_col : str, default='U'
        Column name for U coordinates
    v_col : str, default='V'
        Column name for V coordinates
    figsize : tuple, default=(13, 6)
        Figure size (width, height) in inches
    point_size : int, default=3
        Size of scatter plot points
    alpha_val : float, default=0.6
        Transparency of scatter plot points
    cmap : str, default='viridis'
        Colormap for amplitude visualization
    selected_color : str, default='red'
        Color for selected points
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Figure object
    axs : np.ndarray of matplotlib.axes.Axes
        Array of axes objects
    """
    # calculate projection and selection mask
    alpha_rad = np.radians(alpha_test)
    projection = dataset[u_col] * np.cos(alpha_rad) + dataset[v_col] * np.sin(alpha_rad)
    distance_to_line = np.abs(dataset[u_col] * np.sin(alpha_rad) - dataset[v_col] * np.cos(alpha_rad))
    mask = distance_to_line <= delta_test
    
    # create figure and axes
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    
    # common scatter plot parameters
    scatter_kwargs = dict(s=point_size, alpha=alpha_val, cmap=cmap, edgecolors='none')
    
    # initial dataset
    sc1 = axs[0].scatter(dataset[u_col], dataset[v_col], 
                         c=dataset[amplitude_col], **scatter_kwargs)
    axs[0].set_xlabel(f'{u_col}, (Earth Diameters)')
    axs[0].set_ylabel(f'{v_col}, (Earth Diameters)')
    axs[0].set_title('Initial Dataset (u,v-coverage)')
    axs[0].set_aspect('equal')
    axs[0].grid(True, alpha=0.3)
    plt.colorbar(sc1, ax=axs[0], label='Visibility Amplitude', 
                 fraction=0.046, pad=0.04)
    
    # dataset with cross-section
    sc2 = axs[1].scatter(dataset[u_col], dataset[v_col], 
                         c=dataset[amplitude_col], **scatter_kwargs)
    axs[1].set_xlabel(f'{u_col}, (Earth Diameters)')
    axs[1].set_ylabel(f'{v_col}, (Earth Diameters)')
    axs[1].set_title(f'Cross-section Dataset: alpha = {alpha_test}, delta = {delta_test}')
    axs[1].set_aspect('equal')
    axs[1].grid(True, alpha=0.3)
    
    # add rectangle for cross-section visualization
    cos_a, sin_a = np.cos(alpha_rad), np.sin(alpha_rad)
    length = max(np.abs(projection).max(), 0.5) * 1.2
    width_vec = np.array([-sin_a, cos_a]) * delta_test
    length_vec = np.array([cos_a, sin_a]) * length
    corners = [
        -length_vec/2 - width_vec,
        -length_vec/2 + width_vec,
        +length_vec/2 + width_vec,
        +length_vec/2 - width_vec
    ]
    rect = plt.Polygon(corners, facecolor='none', edgecolor='red', 
                       linewidth=2, linestyle='--')
    axs[1].add_patch(rect)
    
    # highlight selected points
    axs[1].scatter(dataset[u_col][mask], dataset[v_col][mask], 
                   c=selected_color, s=point_size*2, alpha=0.8, 
                   label='Selected')
    axs[1].legend()
    
    # add colorbar to second plot
    plt.colorbar(sc2, ax=axs[1], label='Visibility Amplitude', 
                 fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.show()
    
    return fig, axs

def plot_visibility_components(filtered_data, baseline_col='Baseline', 
                              amplitude_col='Amplitude', real_col='Re', 
                              imag_col='Im', alpha=0.1, size=5,
                              amplitude_color='blue', real_color='red', 
                              imag_color='yellow', figsize=(13, 5),
                              xlabel='Baseline Projection, (ED)', 
                              ylabel='Visibility Amplitude',
                              title_prefix='Cross-section Dataset',
                              alpha_test=None, delta_test=None,
                              grid=True):
    """
    Plot visibility amplitude, real, and imaginary components vs baseline projection.
    
    Parameters:
    -----------
    filtered_data : pd.DataFrame
        Dataset containing baseline projection and visibility components
    baseline_col : str, default='Baseline'
        Column name for baseline projection values
    amplitude_col : str, default='Amplitude'
        Column name for amplitude values
    real_col : str, default='Re'
        Column name for real part values
    imag_col : str, default='Im'
        Column name for imaginary part values
    alpha : float, default=0.1
        Transparency of points
    size : int, default=5
        Size of points
    amplitude_color : str, default='blue'
        Color for amplitude points
    real_color : str, default='red'
        Color for real part points
    imag_color : str, default='yellow'
        Color for imaginary part points
    figsize : tuple, default=(13, 5)
        Figure size (width, height) in inches
    xlabel : str, default='Baseline Projection, (ED)'
        Label for x-axis
    ylabel : str, default='Visibility Amplitude'
        Label for y-axis
    title_prefix : str, default='Cross-section Dataset'
        Prefix for plot title
    alpha_test : float, optional
        Rotation angle parameter for title
    delta_test : float, optional
        Width parameter for title
    grid : bool, default=True
        Whether to show grid
    
    Returns:
    --------
    None (displays the plot)
    """
    plt.figure(figsize=figsize)
    
    # plot amplitude component
    plt.scatter(filtered_data[baseline_col], 
                filtered_data[amplitude_col], 
                alpha=alpha, 
                s=size,
                c=amplitude_color,
                label='Amplitude')
    
    # plot real component
    plt.scatter(filtered_data[baseline_col], 
                filtered_data[real_col], 
                alpha=alpha, 
                s=size,
                c=real_color,
                label='Real part')
    
    # plot imaginary component
    plt.scatter(filtered_data[baseline_col], 
                filtered_data[imag_col], 
                alpha=alpha, 
                s=size,
                c=imag_color,
                label='Imaginary part')
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    
    # create title
    title_parts = [title_prefix]
    if alpha_test is not None and delta_test is not None:
        title_parts.append(f'alpha = {alpha_test}, delta = {delta_test}')
    title_parts.append('Visibility Amplitude vs. Baseline Projection')
    
    plt.title('\n'.join(title_parts))
    
    if grid:
        plt.grid(True, alpha=0.3)
    
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_amplitude_phase_with_selection(filtered_data, selected_data, ranges,
                                        baseline_col='Baseline', amplitude_col='Amplitude',
                                        phase_col='Phase',
                                        re_col='Re', im_col='Im', alpha_test=None, delta_test=None,
                                        figsize=(16, 6), alpha_full=0.65, alpha_selected=0.7,
                                        full_color='lightblue', selected_color='red',
                                        edgecolor='darkred', linewidth=0.5):
    """
    Plot amplitude and phase of visibility data with highlighted selected ranges.
    
    Parameters:
    -----------
    filtered_data : pd.DataFrame
        Full cross-section dataset containing all points
    selected_data : pd.DataFrame
        Dataset containing selected points within specified ranges
    ranges : list of tuples
        Baseline ranges used for selection [(start1, end1), (start2, end2), ...]
    baseline_col : str, default='Baseline'
        Column name for baseline projection values
    amplitude_col : str, default='Amplitude'
        Column name for amplitude values
    phase_col: str, default='Phase'
        Column name for phase values
    re_col : str, default='Re'
        Column name for real part values
    im_col : str, default='Im'
        Column name for imaginary part values
    alpha_test : float, optional
        Rotation angle parameter for title
    delta_test : float, optional
        Width parameter for title
    figsize : tuple, default=(16, 6)
        Figure size (width, height) in inches
    alpha_full : float, default=0.65
        Transparency for full dataset points
    alpha_selected : float, default=0.7
        Transparency for selected dataset points
    full_color : str, default='lightblue'
        Color for full dataset points
    selected_color : str, default='red'
        Color for selected dataset points
    edgecolor : str, default='darkred'
        Edge color for selected points
    linewidth : float, default=0.5
        Line width for selected points edges
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Figure object containing both subplots
    axs : numpy.ndarray of matplotlib.axes.Axes
        Array of axes objects [amplitude_ax, phase_ax]
    """ 
    # create figure with two subplots
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    
    # amplitude
    # full dataset
    axs[0].scatter(filtered_data[baseline_col],
                   filtered_data[amplitude_col],
                   alpha=alpha_full,
                   s=8,
                   c=full_color,
                   label=f'Cross-section ({len(filtered_data):,} points)')
    
    # selected data
    axs[0].scatter(selected_data[baseline_col],
                   selected_data[amplitude_col],
                   alpha=alpha_selected,
                   s=12,
                   c=selected_color,
                   edgecolors=edgecolor,
                   linewidth=linewidth,
                   label=f'Selected: {len(selected_data):,} points in {len(ranges)} ranges')
    
    # add vertical lines for ranges
    for i, (start, stop) in enumerate(ranges):
        axs[0].axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        axs[0].axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # configure amplitude plot
    axs[0].set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
    axs[0].set_ylabel('Visibility Amplitude', fontsize=12)
    
    # create title for amplitude plot
    title_parts = []
    if alpha_test is not None and delta_test is not None:
        title_parts.append(f'Cross-section: alpha = {alpha_test}, delta = {delta_test}')
    title_parts.append(f'Selected Ranges: {ranges}')
    axs[0].set_title('Amplitude vs Baseline Projection\n' + '\n'.join(title_parts), 
                     fontsize=13, pad=15)
    
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(fontsize=11, loc='upper right')
    
    # phase
    # full dataset phase
    axs[1].scatter(filtered_data[baseline_col],
                   filtered_data['Phase'],
                   alpha=alpha_full,
                   s=8,
                   c=full_color,
                   label=f'Cross-section ({len(filtered_data):,} points)')
    
    # plot selected data phase
    axs[1].scatter(selected_data[baseline_col],
                   selected_data['Phase'],
                   alpha=alpha_selected,
                   s=12,
                   c=selected_color,
                   edgecolors=edgecolor,
                   linewidth=linewidth,
                   label=f'Selected: {len(selected_data):,} points in {len(ranges)} ranges')
    
    # add vertical lines for ranges
    for i, (start, stop) in enumerate(ranges):
        axs[1].axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        axs[1].axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # configure phase plot
    axs[1].set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
    axs[1].set_ylabel('Phase (radians)', fontsize=12)
    axs[1].set_title('Phase vs Baseline Projection\n' + '\n'.join(title_parts), 
                     fontsize=13, pad=15)
    
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(fontsize=11, loc='upper right')
    
    # adjust layout and show
    plt.tight_layout()
    plt.show()
    
    return fig, axs

def plot_predictions_comparison(filtered_data, selected_data, 
                                results_amplitude, results_phase,
                                used_ranges,
                                plot_amplitude=True, plot_phase=True,
                                baseline_col='Baseline', amplitude_col='Amplitude',
                                phase_col='Phase', alpha_test=None, delta_test=None,
                                figsize=None, subplot_kwargs=None):
    """
    Flexible function to plot amplitude and/or phase with predictions.
    
    Parameters:
    -----------
    filtered_data : pd.DataFrame
        Full cross-section dataset
    selected_data : pd.DataFrame
        Selected points dataset
    results_amplitude : array-like
        Model predictions for amplitude
    results_phase : array-like
        Model predictions for phase
    used_ranges : list of tuples
        Baseline ranges used for selection [(start1, end1), ...]
    plot_amplitude : bool, default=True
        Whether to plot amplitude comparison
    plot_phase : bool, default=True
        Whether to plot phase comparison
    baseline_col : str, default='Baseline'
        Column name for baseline projection
    amplitude_col : str, default='Amplitude'
        Column name for amplitude values
    phase_col : str, default='Phase'
        Column name for phase values
    alpha_test : float, optional
        Rotation angle parameter for title
    delta_test : float, optional
        Width parameter for title
    figsize : tuple, optional
        Figure size, auto-calculated if None
    subplot_kwargs : dict, optional
        Additional arguments for plt.subplots
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
    axs : single Axes or array of Axes
    
    Notes:
    ------
    Both results_amplitude and results_phase should have same length as selected_data
    """
    # validate inputs
    if len(results_amplitude) != len(selected_data):
        raise ValueError(f"results_amplitude length ({len(results_amplitude)}) "
                         f"must match selected_data length ({len(selected_data)})")
    
    if len(results_phase) != len(selected_data):
        raise ValueError(f"results_phase length ({len(results_phase)}) "
                         f"must match selected_data length ({len(selected_data)})")
    
    # determine number of subplots
    n_plots = plot_amplitude + plot_phase
    if n_plots == 0:
        raise ValueError("At least one of plot_amplitude or plot_phase must be True")
    
    # auto-calculate figsize if not provided
    if figsize is None:
        figsize = (6 * n_plots + 4, 6)
    
    # create subplots
    if subplot_kwargs is None:
        subplot_kwargs = {}
    
    if n_plots > 1:
        fig, axs = plt.subplots(1, n_plots, figsize=figsize, **subplot_kwargs)
        axs = axs.flatten()
    else:
        fig, ax = plt.subplots(figsize=figsize, **subplot_kwargs)
        axs = [ax]
    
    # create common title parts
    title_parts = []
    if alpha_test is not None and delta_test is not None:
        title_parts.append(f'Cross-section: alpha = {alpha_test}, delta = {delta_test}')
    title_parts.append(f'Selected Ranges: {used_ranges}')
    
    ax_index = 0
    
    # amplitude
    if plot_amplitude:
        ax = axs[ax_index]
        ax_index += 1
        
        # plot data
        ax.scatter(filtered_data[baseline_col], filtered_data[amplitude_col],
                   alpha=0.65, s=8, c='lightblue',
                   label=f'Cross-section ({len(filtered_data):,} points)')
        
        ax.scatter(selected_data[baseline_col], selected_data[amplitude_col],
                   alpha=0.7, s=12, c='red', edgecolors='darkred', linewidth=0.5,
                   label=f'Selected data: {len(selected_data):,} points')
        
        ax.scatter(selected_data[baseline_col], results_amplitude,
                   alpha=0.7, s=25, c='yellow', edgecolors='orange',
                   linewidth=1.0, marker='s',
                   label=f'KAN predictions ({len(selected_data):,} points)')
        
        # add range markers
        for start, stop in used_ranges:
            ax.axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
            ax.axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        
        # configure
        ax.set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
        ax.set_ylabel('Visibility Amplitude', fontsize=12)
        ax.set_title('Amplitude vs Baseline Projection\n' + '\n'.join(title_parts), 
                     fontsize=13, pad=15)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='upper right')
    
    # phase
    if plot_phase:
        ax = axs[ax_index] if n_plots > 1 else axs[0]
        
        # plot data
        ax.scatter(filtered_data[baseline_col], filtered_data[phase_col],
                   alpha=0.65, s=8, c='lightblue',
                   label=f'Cross-section ({len(filtered_data):,} points)')
        
        ax.scatter(selected_data[baseline_col], selected_data[phase_col],
                   alpha=0.7, s=12, c='red', edgecolors='darkred', linewidth=0.5,
                   label=f'Selected data: {len(selected_data):,} points')
        
        ax.scatter(selected_data[baseline_col], results_phase,
                   alpha=0.7, s=25, c='yellow', edgecolors='orange',
                   linewidth=1.0, marker='s',
                   label=f'KAN predictions ({len(selected_data):,} points)')
        
        # add range markers
        for start, stop in used_ranges:
            ax.axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
            ax.axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        
        # configure
        ax.set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
        ax.set_ylabel('Visibility Phase (radians)', fontsize=12)
        ax.set_title('Phase vs Baseline Projection\n' + '\n'.join(title_parts), 
                     fontsize=13, pad=15)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
    return fig, axs

def plot_whole_predictions(filtered_data, results_amplitude, results_phase=None,
                                    used_ranges=None, plot_amplitude=True, plot_phase=True,
                                    baseline_col='Baseline', amplitude_col='Amplitude',
                                    phase_col='Phase', title_prefix='Total Selected Cross-section',
                                    alpha_test=None, delta_test=None, figsize=None):
    """
    Flexible function to plot predictions for entire dataset.
    
    Parameters:
    -----------
    title_prefix : str, default='Total Selected Cross-section'
        Prefix for plot titles
    plot_amplitude : bool, default=True
        Whether to plot amplitude
    plot_phase : bool, default=True
        Whether to plot phase
    figsize : tuple, optional
        Figure size, auto-calculated if None
    """
    # determine number of subplots
    n_plots = plot_amplitude + plot_phase
    if n_plots == 0:
        raise ValueError("At least one of plot_amplitude or plot_phase must be True")
    
    # auto-calculate figsize
    if figsize is None:
        figsize = (6 * n_plots + 4, 6)
    
    # create subplots
    if n_plots > 1:
        fig, axs = plt.subplots(1, n_plots, figsize=figsize)
        axs = axs.flatten()
    else:
        fig, ax = plt.subplots(figsize=figsize)
        axs = [ax]
    
    # create title parts
    title_parts = [title_prefix]
    if alpha_test is not None and delta_test is not None:
        title_parts.append(f'Cross-section: alpha = {alpha_test}, delta = {delta_test}')
    
    if used_ranges:
        title_parts.append(f'Selected Ranges: {used_ranges}')
    
    ax_index = 0
    
    # amplitude
    if plot_amplitude:
        ax = axs[ax_index]
        ax_index += 1
        
        # plot
        ax.scatter(filtered_data[baseline_col], filtered_data[amplitude_col],
                   alpha=0.65, s=8, c='lightblue',
                   label=f'Original ({len(filtered_data):,} points)')
        
        ax.scatter(filtered_data[baseline_col], results_amplitude,
                   alpha=0.7, s=25, c='yellow', edgecolors='orange',
                   linewidth=1.0, marker='s',
                   label=f'Predictions ({len(filtered_data):,} points)')
        
        # add range markers
        if used_ranges:
            for start, stop in used_ranges:
                ax.axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
                ax.axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        
        # configure
        ax.set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
        ax.set_ylabel('Visibility Amplitude', fontsize=12)
        ax.set_title('\n'.join(title_parts), fontsize=13, pad=15)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='upper right')
    
    # phase
    if plot_phase:
        ax = axs[ax_index] if n_plots > 1 else axs[0]
        
        if results_phase is None:
            raise ValueError("results_phase must be provided when plot_phase=True")
        
        # plot
        ax.scatter(filtered_data[baseline_col], filtered_data[phase_col],
                   alpha=0.65, s=8, c='lightblue',
                   label=f'Original ({len(filtered_data):,} points)')
        
        ax.scatter(filtered_data[baseline_col], results_phase,
                   alpha=0.7, s=25, c='yellow', edgecolors='orange',
                   linewidth=1.0, marker='s',
                   label=f'Predictions ({len(filtered_data):,} points)')
        
        # add range markers
        if used_ranges:
            for start, stop in used_ranges:
                ax.axvline(start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
                ax.axvline(stop, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        
        # configure
        ax.set_xlabel(f'{baseline_col}, (Earth Diameters)', fontsize=12)
        ax.set_ylabel('Visibility Phase (radians)', fontsize=12)
        ax.set_title('\n'.join(title_parts), fontsize=13, pad=15)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='upper right')
    
    plt.tight_layout()
    plt.show()
    
    return fig, axs

def plot_residuals_analysis(filtered_data, results_amplitude, results_phase,
                            baseline_col='Baseline',
                            amplitude_col='Amplitude',
                            phase_col='Phase', alpha_test=None, delta_test=None,
                            figsize=(16, 8), return_stats=False):
    """
    Comprehensive residual analysis with multiple plots and statistics.
    
    Parameters:
    -----------
    results_amplitude : array-like
        Amplitude predictions
    results_phase : array-like, optional
        Direct phase predictions. If None, calculated from results_denormalized
    results_denormalized : array-like, optional
        Denormalized predictions [Re, Im] for phase calculation
    phase_col : str, optional
        Column name for phase in filtered_data. If None, calculated from Re/Im
    return_stats : bool, default=False
        If True, return dictionary with all statistics
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Figure with residual analysis plots
    stats : dict (optional)
        Dictionary with all calculated statistics if return_stats=True
    """
    # prepare data
    results_amplitude = np.asarray(results_amplitude).flatten()
    
    # calculate amplitude residuals and statistics
    amplitude_residuals = filtered_data[amplitude_col] - results_amplitude
    rmse_amplitude = np.sqrt(np.mean(amplitude_residuals ** 2))
    mae_amplitude = np.mean(np.abs(amplitude_residuals))
    
    # prepare phase data
    results_phase = np.asarray(results_phase).flatten()
    
    # calculate phase residuals
    phase_residuals = (filtered_data[phase_col] - results_phase + np.pi) % (2 * np.pi) - np.pi
    rmse_phase = np.sqrt(np.mean(phase_residuals ** 2))
    mae_phase = np.mean(np.abs(phase_residuals))
    
    # create figure with 4 subplots
    fig, axs = plt.subplots(2, 2, figsize=figsize)
    axs = axs.flatten()
    
    # title parts
    title_parts = []
    if alpha_test is not None and delta_test is not None:
        title_parts.append(f'alpha = {alpha_test}, delta = {delta_test}')
    
    # amplitude residuals vs baseline
    axs[0].scatter(filtered_data[baseline_col], amplitude_residuals,
                   alpha=0.6, s=10, c='blue')
    axs[0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
    axs[0].set_xlabel(f'{baseline_col}, (Earth Diameters)')
    axs[0].set_ylabel('Amplitude Residual')
    axs[0].set_title(f'Amplitude Residuals (RMSE: {rmse_amplitude:.5f})')
    axs[0].grid(True, alpha=0.3)
    
    # phase residuals vs baseline
    axs[1].scatter(filtered_data[baseline_col], phase_residuals,
                   alpha=0.6, s=10, c='green')
    axs[1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
    axs[1].set_xlabel(f'{baseline_col}, (Earth Diameters)')
    axs[1].set_ylabel('Phase Residual (radians)')
    axs[1].set_title(f'Phase Residuals (RMSE: {rmse_phase:.5f})')
    axs[1].grid(True, alpha=0.3)
    
    # amplitude residuals histogram
    axs[2].hist(amplitude_residuals, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axs[2].axvline(x=0, color='red', linestyle='--', alpha=0.7)
    axs[2].set_xlabel('Amplitude Residual')
    axs[2].set_ylabel('Frequency')
    axs[2].set_title(f'Amplitude Residual Distribution\nMean: {amplitude_residuals.mean():.5f}, '
                     f'Std: {amplitude_residuals.std():.5f}')
    axs[2].grid(True, alpha=0.3)
    
    # phase residuals histogram
    axs[3].hist(phase_residuals, bins=50, alpha=0.7, color='green', edgecolor='black')
    axs[3].axvline(x=0, color='red', linestyle='--', alpha=0.7)
    axs[3].set_xlabel('Phase Residual (radians)')
    axs[3].set_ylabel('Frequency')
    axs[3].set_title(f'Phase Residual Distribution\nMean: {phase_residuals.mean():.5f}, '
                     f'Std: {phase_residuals.std():.5f}')
    axs[3].grid(True, alpha=0.3)
    
    # main title
    if title_parts:
        fig.suptitle(f'Residual Analysis - {title_parts[0]}', fontsize=14, y=1.02)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"Residuals statistics:\n")
    print(f"Amplitude:")
    print(f"- RMSE: {rmse_amplitude:.5f}")
    print(f"- MAE: {mae_amplitude:.5f}")
    print(f"- Mean residual: {amplitude_residuals.mean():.5f}")
    print(f"- Std residual: {amplitude_residuals.std():.5f}\n")
    print(f"Phase:")
    print(f"- RMSE: {rmse_phase:.5f}")
    print(f"- MAE: {mae_phase:.5f}")
    print(f"- Mean residual: {phase_residuals.mean():.5f}")
    print(f"- Std residual: {phase_residuals.std():.5f}")
    
    if return_stats:
        stats = {
            'rmse_amplitude': rmse_amplitude,
            'mae_amplitude': mae_amplitude,
            'amplitude_residuals_mean': amplitude_residuals.mean(),
            'amplitude_residuals_std': amplitude_residuals.std(),
            'amplitude_residuals': amplitude_residuals,
            'rmse_phase': rmse_phase,
            'mae_phase': mae_phase,
            'phase_residuals_mean': phase_residuals.mean(),
            'phase_residuals_std': phase_residuals.std(),
            'phase_residuals': phase_residuals
        }
        return fig, stats
    
    return fig
