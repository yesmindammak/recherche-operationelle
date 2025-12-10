"""
Projet RO - Sac-à-Dos Multidimensionnel
Application de Programmation Linéaire en Nombres Entiers (PLNE)
Utilise PyQt5 et Gurobi pour résoudre le problème d'optimisation
"""

import sys
import json
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem,
                             QLabel, QSpinBox, QDoubleSpinBox, QGroupBox, QTextEdit,
                             QMessageBox, QTabWidget, QHeaderView, QComboBox, QCheckBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np


class OptimizationThread(QThread):
    """Thread pour exécuter l'optimisation sans bloquer l'interface"""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, items_data, constraints, dependencies, incompatibilities):
        super().__init__()
        self.items_data = items_data
        self.constraints = constraints
        self.dependencies = dependencies
        self.incompatibilities = incompatibilities

    def run(self):
        try:
            result = self.solve_knapsack()
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

    def solve_knapsack(self):
        """Résolution du problème de sac-à-dos multidimensionnel avec Gurobi"""
        n = len(self.items_data)

        # Création du modèle
        model = gp.Model("Sac_a_Dos_Multidimensionnel")
        model.setParam('OutputFlag', 0)  # Désactiver les logs Gurobi

        # Variables de décision (binaires)
        x = model.addVars(n, vtype=GRB.BINARY, name="x")

        # Fonction objectif : Maximiser la valeur totale
        model.setObjective(
            gp.quicksum(self.items_data[i]['valeur'] * x[i] for i in range(n)),
            GRB.MAXIMIZE
        )

        # Contrainte de poids
        model.addConstr(
            gp.quicksum(self.items_data[i]['poids'] * x[i] for i in range(n))
            <= self.constraints['poids_max'],
            "contrainte_poids"
        )

        # Contrainte de volume
        model.addConstr(
            gp.quicksum(self.items_data[i]['volume'] * x[i] for i in range(n))
            <= self.constraints['volume_max'],
            "contrainte_volume"
        )

        # Contrainte de budget
        model.addConstr(
            gp.quicksum(self.items_data[i]['cout'] * x[i] for i in range(n))
            <= self.constraints['budget_max'],
            "contrainte_budget"
        )

        # Contrainte de temps
        model.addConstr(
            gp.quicksum(self.items_data[i]['temps'] * x[i] for i in range(n))
            <= self.constraints['temps_max'],
            "contrainte_temps"
        )

        # Contraintes de dépendance : Si i est sélectionné, j doit l'être aussi
        for dep in self.dependencies:
            i, j = dep['item_source'], dep['item_requis']
            if i < n and j < n:
                model.addConstr(x[i] <= x[j], f"dependance_{i}_{j}")

        # Contraintes d'incompatibilité : i et j ne peuvent pas être sélectionnés ensemble
        for incomp in self.incompatibilities:
            i, j = incomp['item1'], incomp['item2']
            if i < n and j < n:
                model.addConstr(x[i] + x[j] <= 1, f"incompatibilite_{i}_{j}")

        # Optimisation
        model.optimize()

        # Extraction des résultats
        if model.status == GRB.OPTIMAL:
            selected_items = [i for i in range(n) if x[i].X > 0.5]

            total_value = sum(self.items_data[i]['valeur'] for i in selected_items)
            total_weight = sum(self.items_data[i]['poids'] for i in selected_items)
            total_volume = sum(self.items_data[i]['volume'] for i in selected_items)
            total_cost = sum(self.items_data[i]['cout'] for i in selected_items)
            total_time = sum(self.items_data[i]['temps'] for i in selected_items)

            return {
                'status': 'optimal',
                'objective_value': total_value,
                'selected_items': selected_items,
                'total_weight': total_weight,
                'total_volume': total_volume,
                'total_cost': total_cost,
                'total_time': total_time,
                'computation_time': model.Runtime
            }
        else:
            return {
                'status': 'infeasible',
                'message': 'Aucune solution réalisable trouvée'
            }


class KnapsackApp(QMainWindow):
    """Application principale pour le sac-à-dos multidimensionnel"""

    def __init__(self):
        super().__init__()
        self.items_data = []
        self.dependencies = []
        self.incompatibilities = []
        self.result = None
        self.init_ui()

    def init_ui(self):
        """Initialisation de l'interface utilisateur"""
        self.setWindowTitle("Sac-à-Dos Multidimensionnel - Projet RO")
        self.setGeometry(100, 100, 1400, 900)

        # Widget central avec onglets
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # Titre
        title = QLabel("🎒 Optimisation du Sac-à-Dos Multidimensionnel")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Onglets
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # Onglet 1: Saisie des données
        self.tab_input = QWidget()
        self.init_input_tab()
        self.tabs.addTab(self.tab_input, "📝 Saisie des Données")

        # Onglet 2: Résultats
        self.tab_results = QWidget()
        self.init_results_tab()
        self.tabs.addTab(self.tab_results, "📊 Résultats")

        # Onglet 3: Visualisation
        self.tab_viz = QWidget()
        self.init_viz_tab()
        self.tabs.addTab(self.tab_viz, "📈 Visualisation")

    def init_input_tab(self):
        """Initialisation de l'onglet de saisie des données"""
        layout = QVBoxLayout(self.tab_input)

        # Section 1: Contraintes globales
        constraints_group = QGroupBox("Contraintes du Sac-à-Dos")
        constraints_layout = QHBoxLayout()

        self.poids_max = QDoubleSpinBox()
        self.poids_max.setRange(0, 10000)
        self.poids_max.setValue(100)
        self.poids_max.setSuffix(" kg")

        self.volume_max = QDoubleSpinBox()
        self.volume_max.setRange(0, 10000)
        self.volume_max.setValue(150)
        self.volume_max.setSuffix(" L")

        self.budget_max = QDoubleSpinBox()
        self.budget_max.setRange(0, 100000)
        self.budget_max.setValue(5000)
        self.budget_max.setSuffix(" €")

        self.temps_max = QDoubleSpinBox()
        self.temps_max.setRange(0, 1000)
        self.temps_max.setValue(48)
        self.temps_max.setSuffix(" h")

        constraints_layout.addWidget(QLabel("Poids max:"))
        constraints_layout.addWidget(self.poids_max)
        constraints_layout.addWidget(QLabel("Volume max:"))
        constraints_layout.addWidget(self.volume_max)
        constraints_layout.addWidget(QLabel("Budget max:"))
        constraints_layout.addWidget(self.budget_max)
        constraints_layout.addWidget(QLabel("Temps max:"))
        constraints_layout.addWidget(self.temps_max)

        constraints_group.setLayout(constraints_layout)
        layout.addWidget(constraints_group)

        # Section 2: Tableau des objets
        items_group = QGroupBox("Liste des Objets")
        items_layout = QVBoxLayout()

        # Boutons de gestion
        buttons_layout = QHBoxLayout()

        self.num_items = QSpinBox()
        self.num_items.setRange(1, 100)
        self.num_items.setValue(10)

        btn_generate = QPushButton("🔄 Générer Tableau")
        btn_generate.clicked.connect(self.generate_items_table)

        btn_add = QPushButton("➕ Ajouter Objet")
        btn_add.clicked.connect(self.add_item)

        btn_remove = QPushButton("➖ Supprimer Objet")
        btn_remove.clicked.connect(self.remove_item)

        btn_example = QPushButton("💡 Données Exemple")
        btn_example.clicked.connect(self.load_example_data)

        buttons_layout.addWidget(QLabel("Nombre d'objets:"))
        buttons_layout.addWidget(self.num_items)
        buttons_layout.addWidget(btn_generate)
        buttons_layout.addWidget(btn_add)
        buttons_layout.addWidget(btn_remove)
        buttons_layout.addWidget(btn_example)
        buttons_layout.addStretch()

        items_layout.addLayout(buttons_layout)

        # Tableau des objets
        self.items_table = QTableWidget()
        self.items_table.setColumnCount(6)
        self.items_table.setHorizontalHeaderLabels([
            "Nom", "Valeur (€)", "Poids (kg)", "Volume (L)", "Coût (€)", "Temps (h)"
        ])
        self.items_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        items_layout.addWidget(self.items_table)

        items_group.setLayout(items_layout)
        layout.addWidget(items_group)

        # Section 3: Contraintes avancées
        advanced_group = QGroupBox("Contraintes Avancées")
        advanced_layout = QHBoxLayout()

        # Dépendances
        dep_layout = QVBoxLayout()
        dep_layout.addWidget(QLabel("Dépendances (i → j):"))

        dep_input_layout = QHBoxLayout()
        self.dep_item_source = QSpinBox()
        self.dep_item_source.setRange(0, 99)
        self.dep_item_requis = QSpinBox()
        self.dep_item_requis.setRange(0, 99)
        btn_add_dep = QPushButton("Ajouter")
        btn_add_dep.clicked.connect(self.add_dependency)

        dep_input_layout.addWidget(QLabel("Objet:"))
        dep_input_layout.addWidget(self.dep_item_source)
        dep_input_layout.addWidget(QLabel("→ Requis:"))
        dep_input_layout.addWidget(self.dep_item_requis)
        dep_input_layout.addWidget(btn_add_dep)

        dep_layout.addLayout(dep_input_layout)
        self.dep_list = QTextEdit()
        self.dep_list.setMaximumHeight(100)
        self.dep_list.setReadOnly(True)
        dep_layout.addWidget(self.dep_list)

        # Incompatibilités
        incomp_layout = QVBoxLayout()
        incomp_layout.addWidget(QLabel("Incompatibilités (i ⊗ j):"))

        incomp_input_layout = QHBoxLayout()
        self.incomp_item1 = QSpinBox()
        self.incomp_item1.setRange(0, 99)
        self.incomp_item2 = QSpinBox()
        self.incomp_item2.setRange(0, 99)
        btn_add_incomp = QPushButton("Ajouter")
        btn_add_incomp.clicked.connect(self.add_incompatibility)

        incomp_input_layout.addWidget(QLabel("Objet:"))
        incomp_input_layout.addWidget(self.incomp_item1)
        incomp_input_layout.addWidget(QLabel("⊗ Objet:"))
        incomp_input_layout.addWidget(self.incomp_item2)
        incomp_input_layout.addWidget(btn_add_incomp)

        incomp_layout.addLayout(incomp_input_layout)
        self.incomp_list = QTextEdit()
        self.incomp_list.setMaximumHeight(100)
        self.incomp_list.setReadOnly(True)
        incomp_layout.addWidget(self.incomp_list)

        advanced_layout.addLayout(dep_layout)
        advanced_layout.addLayout(incomp_layout)
        advanced_group.setLayout(advanced_layout)
        layout.addWidget(advanced_group)

        # Bouton d'optimisation
        btn_optimize = QPushButton("🚀 LANCER L'OPTIMISATION")
        btn_optimize.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 16px;
                font-weight: bold;
                padding: 15px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        btn_optimize.clicked.connect(self.run_optimization)
        layout.addWidget(btn_optimize)

    def init_results_tab(self):
        """Initialisation de l'onglet des résultats"""
        layout = QVBoxLayout(self.tab_results)

        # Résumé des résultats
        self.results_summary = QTextEdit()
        self.results_summary.setReadOnly(True)
        self.results_summary.setFont(QFont("Courier", 10))
        layout.addWidget(QLabel("📋 Résumé de l'Optimisation:"))
        layout.addWidget(self.results_summary)

        # Tableau des objets sélectionnés
        layout.addWidget(QLabel("✅ Objets Sélectionnés:"))
        self.selected_items_table = QTableWidget()
        self.selected_items_table.setColumnCount(6)
        self.selected_items_table.setHorizontalHeaderLabels([
            "Nom", "Valeur (€)", "Poids (kg)", "Volume (L)", "Coût (€)", "Temps (h)"
        ])
        self.selected_items_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.selected_items_table)

    def init_viz_tab(self):
        """Initialisation de l'onglet de visualisation"""
        layout = QVBoxLayout(self.tab_viz)

        # Canvas Matplotlib
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def generate_items_table(self):
        """Génère un tableau vide pour saisir les objets"""
        n = self.num_items.value()
        self.items_table.setRowCount(n)

        for i in range(n):
            self.items_table.setItem(i, 0, QTableWidgetItem(f"Objet_{i}"))
            for j in range(1, 6):
                self.items_table.setItem(i, j, QTableWidgetItem("0"))

    def add_item(self):
        """Ajoute une ligne au tableau"""
        row = self.items_table.rowCount()
        self.items_table.insertRow(row)
        self.items_table.setItem(row, 0, QTableWidgetItem(f"Objet_{row}"))
        for j in range(1, 6):
            self.items_table.setItem(row, j, QTableWidgetItem("0"))

    def remove_item(self):
        """Supprime la ligne sélectionnée"""
        current_row = self.items_table.currentRow()
        if current_row >= 0:
            self.items_table.removeRow(current_row)

    def load_example_data(self):
        """Charge des données d'exemple pour une expédition"""
        example_items = [
            ("Tente", 500, 3.5, 15, 200, 1),
            ("Sac_Couchage", 400, 2.0, 12, 150, 0.5),
            ("Réchaud", 300, 1.5, 5, 80, 0.5),
            ("Nourriture", 800, 10, 25, 300, 2),
            ("Eau", 1000, 15, 20, 0, 0),
            ("Vêtements", 200, 4, 18, 100, 1),
            ("Trousse_Premiers_Secours", 600, 1, 3, 50, 0.5),
            ("GPS", 350, 0.3, 0.5, 200, 0),
            ("Lampe", 150, 0.5, 1, 30, 0),
            ("Corde", 250, 2, 8, 40, 0.5),
            ("Couteau", 180, 0.2, 0.3, 50, 0),
            ("Boussole", 100, 0.1, 0.2, 25, 0),
        ]

        self.items_table.setRowCount(len(example_items))
        for i, item in enumerate(example_items):
            for j, value in enumerate(item):
                self.items_table.setItem(i, j, QTableWidgetItem(str(value)))

        # Contraintes exemple
        self.poids_max.setValue(50)
        self.volume_max.setValue(80)
        self.budget_max.setValue(1000)
        self.temps_max.setValue(5)

        QMessageBox.information(self, "Données Chargées",
                                "Données d'exemple d'une expédition chargées avec succès!")

    def add_dependency(self):
        """Ajoute une contrainte de dépendance"""
        source = self.dep_item_source.value()
        requis = self.dep_item_requis.value()

        if source == requis:
            QMessageBox.warning(self, "Erreur", "Un objet ne peut pas dépendre de lui-même!")
            return

        self.dependencies.append({'item_source': source, 'item_requis': requis})
        self.update_dependencies_display()

    def add_incompatibility(self):
        """Ajoute une contrainte d'incompatibilité"""
        item1 = self.incomp_item1.value()
        item2 = self.incomp_item2.value()

        if item1 == item2:
            QMessageBox.warning(self, "Erreur", "Un objet ne peut pas être incompatible avec lui-même!")
            return

        self.incompatibilities.append({'item1': item1, 'item2': item2})
        self.update_incompatibilities_display()

    def update_dependencies_display(self):
        """Met à jour l'affichage des dépendances"""
        text = "\n".join([f"Objet {d['item_source']} → Objet {d['item_requis']}"
                          for d in self.dependencies])
        self.dep_list.setText(text)

    def update_incompatibilities_display(self):
        """Met à jour l'affichage des incompatibilités"""
        text = "\n".join([f"Objet {i['item1']} ⊗ Objet {i['item2']}"
                          for i in self.incompatibilities])
        self.incomp_list.setText(text)

    def collect_data(self):
        """Collecte les données du tableau"""
        self.items_data = []

        for i in range(self.items_table.rowCount()):
            try:
                item = {
                    'nom': self.items_table.item(i, 0).text(),
                    'valeur': float(self.items_table.item(i, 1).text()),
                    'poids': float(self.items_table.item(i, 2).text()),
                    'volume': float(self.items_table.item(i, 3).text()),
                    'cout': float(self.items_table.item(i, 4).text()),
                    'temps': float(self.items_table.item(i, 5).text())
                }
                self.items_data.append(item)
            except (AttributeError, ValueError):
                QMessageBox.warning(self, "Erreur", f"Données invalides à la ligne {i + 1}")
                return False

        return True

    def run_optimization(self):
        """Lance l'optimisation dans un thread séparé"""
        if not self.collect_data():
            return

        if len(self.items_data) == 0:
            QMessageBox.warning(self, "Erreur", "Aucun objet défini!")
            return

        constraints = {
            'poids_max': self.poids_max.value(),
            'volume_max': self.volume_max.value(),
            'budget_max': self.budget_max.value(),
            'temps_max': self.temps_max.value()
        }

        # Lancer le thread d'optimisation
        self.opt_thread = OptimizationThread(
            self.items_data, constraints,
            self.dependencies, self.incompatibilities
        )
        self.opt_thread.finished.connect(self.display_results)
        self.opt_thread.error.connect(self.display_error)
        self.opt_thread.start()

        QMessageBox.information(self, "Optimisation",
                                "Optimisation en cours... Veuillez patienter.")

    def display_error(self, error_msg):
        """Affiche une erreur"""
        QMessageBox.critical(self, "Erreur d'Optimisation", error_msg)

    def display_results(self, result):
        """Affiche les résultats de l'optimisation"""
        self.result = result

        if result['status'] == 'optimal':
            # Résumé textuel
            summary = f"""
╔════════════════════════════════════════════════════════════╗
║           RÉSULTATS DE L'OPTIMISATION                      ║
╚════════════════════════════════════════════════════════════╝

✅ STATUT: Solution optimale trouvée

💰 VALEUR TOTALE MAXIMISÉE: {result['objective_value']:.2f} €

📦 RESSOURCES UTILISÉES:
   • Poids total:   {result['total_weight']:.2f} / {self.poids_max.value():.2f} kg
   • Volume total:  {result['total_volume']:.2f} / {self.volume_max.value():.2f} L
   • Coût total:    {result['total_cost']:.2f} / {self.budget_max.value():.2f} €
   • Temps total:   {result['total_time']:.2f} / {self.temps_max.value():.2f} h

📊 NOMBRE D'OBJETS SÉLECTIONNÉS: {len(result['selected_items'])} / {len(self.items_data)}

⏱️  TEMPS DE CALCUL: {result['computation_time']:.3f} secondes
"""
            self.results_summary.setText(summary)

            # Tableau des objets sélectionnés
            selected = result['selected_items']
            self.selected_items_table.setRowCount(len(selected))

            for row, idx in enumerate(selected):
                item = self.items_data[idx]
                self.selected_items_table.setItem(row, 0, QTableWidgetItem(item['nom']))
                self.selected_items_table.setItem(row, 1, QTableWidgetItem(f"{item['valeur']:.2f}"))
                self.selected_items_table.setItem(row, 2, QTableWidgetItem(f"{item['poids']:.2f}"))
                self.selected_items_table.setItem(row, 3, QTableWidgetItem(f"{item['volume']:.2f}"))
                self.selected_items_table.setItem(row, 4, QTableWidgetItem(f"{item['cout']:.2f}"))
                self.selected_items_table.setItem(row, 5, QTableWidgetItem(f"{item['temps']:.2f}"))

            # Visualisation
            self.create_visualizations()

            # Passer à l'onglet résultats
            self.tabs.setCurrentIndex(1)

            QMessageBox.information(self, "Succès", "Optimisation terminée avec succès!")
        else:
            QMessageBox.warning(self, "Aucune Solution", result['message'])

    def create_visualizations(self):
        """Crée les graphiques de visualisation"""
        self.figure.clear()

        result = self.result
        selected = result['selected_items']

        # 4 sous-graphiques
        ax1 = self.figure.add_subplot(2, 2, 1)
        ax2 = self.figure.add_subplot(2, 2, 2)
        ax3 = self.figure.add_subplot(2, 2, 3)
        ax4 = self.figure.add_subplot(2, 2, 4)

        # Graphique 1: Utilisation des ressources
        resources = ['Poids', 'Volume', 'Budget', 'Temps']
        used = [
            result['total_weight'] / self.poids_max.value() * 100,
            result['total_volume'] / self.volume_max.value() * 100,
            result['total_cost'] / self.budget_max.value() * 100,
            result['total_time'] / self.temps_max.value() * 100
        ]

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        bars = ax1.barh(resources, used, color=colors)
        ax1.set_xlabel('Utilisation (%)')
        ax1.set_title('Utilisation des Ressources')
        ax1.set_xlim(0, 100)

        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width + 2, bar.get_y() + bar.get_height() / 2,
                     f'{used[i]:.1f}%', va='center')

        # Graphique 2: Objets sélectionnés vs non sélectionnés
        labels = ['Sélectionnés', 'Non sélectionnés']
        sizes = [len(selected), len(self.items_data) - len(selected)]
        colors_pie = ['#66BB6A', '#EF5350']
        explode = (0.1, 0)

        ax2.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                autopct='%1.1f%%', shadow=True, startangle=90)
        ax2.set_title('Répartition des Objets')

        # Graphique 3: Valeur par objet sélectionné
        if len(selected) > 0:
            item_names = [self.items_data[i]['nom'] for i in selected]
            item_values = [self.items_data[i]['valeur'] for i in selected]

            # Limiter à 10 objets pour la lisibilité
            if len(item_names) > 10:
                sorted_items = sorted(zip(item_names, item_values),
                                      key=lambda x: x[1], reverse=True)
                item_names = [x[0] for x in sorted_items[:10]]
                item_values = [x[1] for x in sorted_items[:10]]

            ax3.barh(item_names, item_values, color='#9C27B0')
            ax3.set_xlabel('Valeur (€)')
            ax3.set_title('Valeur des Objets Sélectionnés (Top 10)')
            ax3.invert_yaxis()

        # Graphique 4: Comparaison poids vs valeur
        all_weights = [item['poids'] for item in self.items_data]
        all_values = [item['valeur'] for item in self.items_data]

        # Objets sélectionnés
        selected_weights = [self.items_data[i]['poids'] for i in selected]
        selected_values = [self.items_data[i]['valeur'] for i in selected]

        # Objets non sélectionnés
        not_selected = [i for i in range(len(self.items_data)) if i not in selected]
        not_selected_weights = [self.items_data[i]['poids'] for i in not_selected]
        not_selected_values = [self.items_data[i]['valeur'] for i in not_selected]

        ax4.scatter(not_selected_weights, not_selected_values,
                    c='lightcoral', s=100, alpha=0.6, label='Non sélectionnés')
        ax4.scatter(selected_weights, selected_values,
                    c='green', s=100, alpha=0.8, label='Sélectionnés', marker='^')
        ax4.set_xlabel('Poids (kg)')
        ax4.set_ylabel('Valeur (€)')
        ax4.set_title('Rapport Valeur/Poids des Objets')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()


def main():
    """Point d'entrée de l'application"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Style moderne

    window = KnapsackApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()