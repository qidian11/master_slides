from manim import *
import numpy as np

# ============================================================
# Unified visual style
# Reference palette: pale blue contours, burgundy core,
# vivid rose-pink motion accents, soft translucent glow.
# ============================================================
BG = "#FFFFFF"
INK = "#24152F"

BLUE = "#69AEE6"
LIGHT_BLUE = "#A9D6F5"
PALE_BLUE = "#E6F3FC"

BURGUNDY = "#742B52"
DARK_BURGUNDY = "#4A1D3D"
PALE_BURGUNDY = "#D8A9BC"

ACTIVE = "#FF4778"
ACTIVE_LIGHT = "#FFB2C6"

STRUCTURE = "#C5D4DF"


class CriticalSlowingDown(Scene):
    """Local updates occur rapidly, while a collective long-wavelength
    mode relaxes only very slowly.
    """

    def construct(self):
        self.camera.background_color = BG

        # Set False when the PowerPoint slide already supplies the title.
        show_title = True

        if show_title:
            title = Text(
                "Critical slowing down",
                font_size=36,
                color=INK,
                weight=BOLD,
            ).to_edge(UP, buff=0.32)
            self.play(FadeIn(title), run_time=0.6)

        # ---------- 1D lattice ----------
        n = 25
        xs = np.linspace(-5.55, 5.55, n)
        baseline_y = -0.35

        lattice_glow = Line(
            [xs[0], baseline_y, 0],
            [xs[-1], baseline_y, 0],
            color=LIGHT_BLUE,
            stroke_width=10,
            stroke_opacity=0.15,
        ).set_z_index(-3)

        lattice = Line(
            [xs[0], baseline_y, 0],
            [xs[-1], baseline_y, 0],
            color=STRUCTURE,
            stroke_width=2,
        ).set_z_index(-2)

        dots = VGroup(*[
            Dot([x, baseline_y, 0], radius=0.095, color=BLUE)
            for x in xs
        ])

        local_label = Text(
            "local updates",
            font_size=23,
            color=DARK_BURGUNDY,
        ).next_to(lattice, DOWN, buff=0.42).shift(LEFT * 3.8)

        # ---------- Slowly relaxing collective mode ----------
        amplitude = ValueTracker(0.58)
        phase = ValueTracker(0.0)

        def wave_point(t):
            return np.array([
                t,
                baseline_y + 1.40
                + amplitude.get_value() * np.sin(0.52 * t + phase.get_value()),
                0,
            ])

        wave_outer_glow = always_redraw(lambda: ParametricFunction(
            wave_point,
            t_range=[-5.55, 5.55],
            color=ACTIVE_LIGHT,
            stroke_width=22,
            stroke_opacity=0.10,
        ).set_z_index(-2))

        wave_inner_glow = always_redraw(lambda: ParametricFunction(
            wave_point,
            t_range=[-5.55, 5.55],
            color=PALE_BURGUNDY,
            stroke_width=13,
            stroke_opacity=0.25,
        ).set_z_index(-1))

        wave = always_redraw(lambda: ParametricFunction(
            wave_point,
            t_range=[-5.55, 5.55],
            color=BURGUNDY,
            stroke_width=6,
        ))

        mode_label = Text(
            "long-wavelength mode",
            font_size=23,
            color=BURGUNDY,
        ).move_to([3.25, 1.95, 0])

        # ---------- Step counter ----------
        step_counter = Integer(0, font_size=27, color=BURGUNDY)
        counter_text = VGroup(
            Text("MCMC steps:", font_size=23, color=INK),
            step_counter,
        ).arrange(RIGHT, buff=0.15)
        counter_text.to_corner(UR, buff=0.44).shift(DOWN * 0.52)

        self.play(
            Create(lattice_glow),
            Create(lattice),
            LaggedStart(*[FadeIn(dot) for dot in dots], lag_ratio=0.025),
            run_time=1.0,
        )
        self.play(
            Create(wave_outer_glow),
            Create(wave_inner_glow),
            Create(wave),
            FadeIn(mode_label),
            FadeIn(local_label),
            FadeIn(counter_text),
            run_time=1.0,
        )

        # ---------- Repeated local proposals ----------
        state = np.sin(0.52 * xs)
        neighborhoods = [3, 8, 13, 18, 22, 6, 16, 11, 20, 4]

        for k, center in enumerate(neighborhoods, start=1):
            ids = list(range(max(0, center - 1), min(n, center + 2)))

            halo_outer = RoundedRectangle(
                width=1.55,
                height=0.76,
                corner_radius=0.20,
                stroke_color=ACTIVE_LIGHT,
                stroke_width=9,
                stroke_opacity=0.24,
                fill_color=ACTIVE_LIGHT,
                fill_opacity=0.08,
            ).move_to([xs[center], baseline_y, 0])

            halo_inner = RoundedRectangle(
                width=1.43,
                height=0.64,
                corner_radius=0.16,
                stroke_color=ACTIVE,
                stroke_width=3,
                fill_color=ACTIVE,
                fill_opacity=0.05,
            ).move_to([xs[center], baseline_y, 0])

            self.play(FadeIn(halo_outer), FadeIn(halo_inner), run_time=0.10)

            updates = []
            for i in ids:
                rng = np.random.default_rng(100 + 10 * k + i)
                state[i] += rng.normal(0.0, 0.35)
                new_y = baseline_y + 0.28 * np.tanh(state[i])
                updates.append(
                    dots[i].animate
                    .move_to([xs[i], new_y, 0])
                    .set_color(ACTIVE)
                    .scale(1.16)
                )

            updates.append(step_counter.animate.set_value(k))
            self.play(*updates, run_time=0.24)

            self.play(
                *[
                    dots[i].animate.set_color(BLUE).scale(1 / 1.16)
                    for i in ids
                ],
                FadeOut(halo_outer),
                FadeOut(halo_inner),
                run_time=0.14,
            )

            # The collective mode changes much less frequently and only slightly.
            if k % 3 == 0:
                self.play(
                    amplitude.animate.set_value(amplitude.get_value() - 0.025),
                    phase.animate.increment_value(0.035),
                    run_time=0.32,
                )

        conclusion = Text(
            "Many local updates, but little global change",
            font_size=28,
            color=BURGUNDY,
            weight=BOLD,
        ).to_edge(DOWN, buff=0.38)

        self.play(
            Indicate(wave, color=ACTIVE, scale_factor=1.02),
            FadeIn(conclusion),
            run_time=1.0,
        )
        self.wait(2)


class TopologicalFreezing(Scene):
    """A chain explores one topological sector, repeatedly attempts to cross
    a barrier, and remains trapped in the same sector.
    """

    def construct(self):
        self.camera.background_color = BG

        # Set False when the PowerPoint slide already supplies the title.
        show_title = True

        if show_title:
            title = Text(
                "Topological freezing",
                font_size=36,
                color=INK,
                weight=BOLD,
            ).to_edge(UP, buff=0.32)
            self.play(FadeIn(title), run_time=0.6)

        # Three broad wells. The center of each well is a topological sector.
        x_min, x_max = -5.8, 5.8
        omega = PI / 2.8
        y_offset = 0.35
        amp = 0.90

        def potential_point(t):
            return np.array([t, y_offset - amp * np.cos(omega * t), 0])

        # Soft blue contour-style echoes outside the main potential curve.
        contour_3 = ParametricFunction(
            lambda t: potential_point(t) + np.array([0, 0.34, 0]),
            t_range=[x_min, x_max],
            color=LIGHT_BLUE,
            stroke_width=11,
            stroke_opacity=0.10,
        ).set_z_index(-4)

        contour_2 = ParametricFunction(
            lambda t: potential_point(t) + np.array([0, 0.22, 0]),
            t_range=[x_min, x_max],
            color=LIGHT_BLUE,
            stroke_width=7,
            stroke_opacity=0.18,
        ).set_z_index(-3)

        contour_1 = ParametricFunction(
            lambda t: potential_point(t) + np.array([0, 0.11, 0]),
            t_range=[x_min, x_max],
            color=BLUE,
            stroke_width=4,
            stroke_opacity=0.26,
        ).set_z_index(-2)

        potential_glow = ParametricFunction(
            potential_point,
            t_range=[x_min, x_max],
            color=PALE_BURGUNDY,
            stroke_width=15,
            stroke_opacity=0.22,
        ).set_z_index(-1)

        potential = ParametricFunction(
            potential_point,
            t_range=[x_min, x_max],
            color=BURGUNDY,
            stroke_width=6,
        )

        # Sector minima lie at x = ...,-5.6, 0, 5.6,...
        minima_x = [-5.6, 0.0, 5.6]
        sector_labels = VGroup(
            MathTex(r"Q=-1", font_size=28, color=DARK_BURGUNDY).move_to([-4.65, -1.13, 0]),
            MathTex(r"Q=0", font_size=28, color=DARK_BURGUNDY).move_to([0.0, -1.13, 0]),
            MathTex(r"Q=1", font_size=28, color=DARK_BURGUNDY).move_to([4.65, -1.13, 0]),
        )

        # Pale blue filled sector regions evoke the reference contour artwork.
        sector_wash = VGroup(*[
            Ellipse(
                width=2.45,
                height=1.35,
                stroke_color=LIGHT_BLUE,
                stroke_width=2,
                stroke_opacity=0.30,
                fill_color=PALE_BLUE,
                fill_opacity=0.28,
            ).move_to([x, -0.20, 0]).set_z_index(-5)
            for x in minima_x
        ])

        self.play(
            LaggedStart(*[FadeIn(e) for e in sector_wash], lag_ratio=0.12),
            Create(contour_3),
            Create(contour_2),
            Create(contour_1),
            Create(potential_glow),
            Create(potential),
            FadeIn(sector_labels),
            run_time=1.5,
        )

        # Markov-chain state in the central sector.
        particle_glow = Dot([0, -0.55, 0], radius=0.25, color=ACTIVE_LIGHT, fill_opacity=0.25)
        particle = Dot([0, -0.55, 0], radius=0.12, color=ACTIVE)
        particle_core = Dot([0, -0.55, 0], radius=0.045, color=DARK_BURGUNDY)
        particle_group = VGroup(particle_glow, particle, particle_core)

        chain_label = Text(
            "MCMC trajectory",
            font_size=23,
            color=BURGUNDY,
        ).move_to([0, 2.05, 0])

        self.play(FadeIn(particle_group), FadeIn(chain_label), run_time=0.6)

        # A short trail records motion inside the central well.
        trail = TracedPath(
            particle.get_center,
            stroke_color=ACTIVE,
            stroke_width=4,
            stroke_opacity=[0.0, 0.75],
            dissipating_time=1.3,
        )
        self.add(trail)

        # Keep the glow and core attached to the main particle.
        particle_glow.add_updater(lambda m: m.move_to(particle.get_center()))
        particle_core.add_updater(lambda m: m.move_to(particle.get_center()))

        def y_on_curve(x):
            return y_offset - amp * np.cos(omega * x)

        # Exploration remains inside Q=0.
        internal_x = [0.45, 0.85, 0.25, -0.55, -0.95, -0.30, 0.55, 0.10]
        for x in internal_x:
            self.play(
                particle.animate.move_to([x, y_on_curve(x), 0]),
                run_time=0.25,
                rate_func=smooth,
            )

        # Attempt to cross the right-hand barrier near x=2.8.
        barrier_x = 2.8
        attempt_points = [1.20, 1.75, 2.20, 2.55]
        for x in attempt_points:
            self.play(
                particle.animate.move_to([x, y_on_curve(x), 0]),
                run_time=0.23,
                rate_func=smooth,
            )

        # Failed-crossing marker, styled like the bright arrows in the reference.
        cross_center = np.array([barrier_x, y_on_curve(barrier_x) + 0.08, 0])
        cross_1 = Line(
            cross_center + np.array([-0.25, -0.25, 0]),
            cross_center + np.array([0.25, 0.25, 0]),
            color=ACTIVE,
            stroke_width=7,
        )
        cross_2 = Line(
            cross_center + np.array([0.25, -0.25, 0]),
            cross_center + np.array([-0.25, 0.25, 0]),
            color=ACTIVE,
            stroke_width=7,
        )

        self.play(
            Create(cross_1),
            Create(cross_2),
            Flash(particle, color=ACTIVE, flash_radius=0.45),
            run_time=0.38,
        )

        # The chain returns to the same topological sector.
        self.play(
            particle.animate.move_to([0.25, y_on_curve(0.25), 0]),
            FadeOut(cross_1),
            FadeOut(cross_2),
            run_time=0.75,
            rate_func=smooth,
        )

        sector_highlight = Ellipse(
            width=2.55,
            height=1.45,
            stroke_color=ACTIVE,
            stroke_width=4,
            stroke_opacity=0.75,
            fill_color=ACTIVE_LIGHT,
            fill_opacity=0.09,
        ).move_to([0, -0.20, 0])

        conclusion = Text(
            "The chain remains trapped in one sector",
            font_size=28,
            color=BURGUNDY,
            weight=BOLD,
        ).to_edge(DOWN, buff=0.35)

        self.play(
            Create(sector_highlight),
            FadeIn(conclusion),
            run_time=0.8,
        )
        self.wait(2)
