from utils import prediction_output_to_trajectories
from scipy import linalg
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import numpy as np
import seaborn as sns
def plot_trajectories(ax,
                      prediction_dict,
                      histories_dict,
                      futures_dict,
                      line_alpha=0.7,
                      line_width=0.2,
                      edge_width=2,
                      circle_edge_width=0.5,
                      node_circle_size=0.3,
                      batch_num=0,
                      kde=False,
                      show_history=True,
                      show_future_points=True,
                      future_point_size=5,
                      future_point_color='red',
                      future_point_marker='o',
                      show_predictions=False,
                      history_linewidth=2.0,        # 新增：历史轨迹线宽
                      ):
    cmap = ['k', 'b', 'y', 'g', 'r']

    for node in histories_dict:
        history = histories_dict[node]
        future = futures_dict[node]

        if np.isnan(history[-1]).any():
            continue

        # 绘制历史轨迹（加粗，默认线宽 2.0）
        if show_history:
            ax.plot(history[:, 0], history[:, 1],
                    'k--',
                    linewidth=history_linewidth,   # 使用更粗的线宽
                    alpha=line_alpha)

        # 绘制真实未来轨迹的点（不连线）
        if show_future_points:
            ax.scatter(future[:, 0], future[:, 1],
                       c=future_point_color,
                       s=future_point_size,
                       marker=future_point_marker,
                       zorder=5,
                       label='Ground Truth')       # 保留 label 但后续可移除图例

        # 当前节点位置
        circle = plt.Circle((history[-1, 0], history[-1, 1]),
                            node_circle_size,
                            facecolor='g',
                            edgecolor='k',
                            lw=circle_edge_width,
                            zorder=3)
        ax.add_artist(circle)

    ax.axis('equal')


def visualize_prediction(ax,
                         prediction_output_dict,
                         dt,
                         max_hl,
                         ph,
                         robot_node=None,
                         map=None,
                         show_history=True,
                         show_future_points=True,
                         future_point_size=5,
                         future_point_color='red',
                         future_point_marker='o',
                         **kwargs):
    """
    可视化预测结果（仅显示真实轨迹点）
    """
    from utils import prediction_output_to_trajectories  # 假设此函数在 utils.py 中

    prediction_dict, histories_dict, futures_dict = prediction_output_to_trajectories(
        prediction_output_dict, dt, max_hl, ph, map=map
    )

    if len(prediction_dict.keys()) == 0:
        return
    ts_key = list(prediction_dict.keys())[0]

    prediction_dict = prediction_dict[ts_key]
    histories_dict = histories_dict[ts_key]
    futures_dict = futures_dict[ts_key]

    if map is not None:
        ax.imshow(map.as_image(), origin='lower', alpha=0.5)

    plot_trajectories(ax,
                      prediction_dict,
                      histories_dict,
                      futures_dict,
                      show_history=show_history,
                      show_future_points=show_future_points,
                      future_point_size=future_point_size,
                      future_point_color=future_point_color,
                      future_point_marker=future_point_marker,
                      **kwargs)


def visualize_distribution(ax,
                           prediction_distribution_dict,
                           map=None,
                           pi_threshold=0.05,
                           **kwargs):
    if map is not None:
        ax.imshow(map.as_image(), origin='lower', alpha=0.5)

    for node, pred_dist in prediction_distribution_dict.items():
        if pred_dist.mus.shape[:2] != (1, 1):
            return

        means = pred_dist.mus.squeeze().cpu().numpy()
        covs = pred_dist.get_covariance_matrix().squeeze().cpu().numpy()
        pis = pred_dist.pis_cat_dist.probs.squeeze().cpu().numpy()

        for timestep in range(means.shape[0]):
            for z_val in range(means.shape[1]):
                mean = means[timestep, z_val]
                covar = covs[timestep, z_val]
                pi = pis[timestep, z_val]

                if pi < pi_threshold:
                    continue

                v, w = linalg.eigh(covar)
                v = 2. * np.sqrt(2.) * np.sqrt(v)
                u = w[0] / linalg.norm(w[0])

                # Plot an ellipse to show the Gaussian component
                angle = np.arctan(u[1] / u[0])
                angle = 180. * angle / np.pi  # convert to degrees
                ell = patches.Ellipse(mean, v[0], v[1], 180. + angle, color='blue' if node.type.name == 'VEHICLE' else 'orange')
                ell.set_edgecolor(None)
                ell.set_clip_box(ax.bbox)
                ell.set_alpha(pi/10)
                ax.add_artist(ell)
