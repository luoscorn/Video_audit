# @Auther  : luoscorn
# @Time    : 2026/7/29: 16:30
# @File    : db.py
from datetime import datetime
import logging
from urllib.parse import quote_plus

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from config import settings
from db.models import Base, ScoreRuleItem, ScoreRuleSet, VideoAuditTask, VideoAuditTaskResult

logger = logging.getLogger(__name__)

# 构建异步 mysql URL
_password = quote_plus(settings.LOCAL_MYSQL_PASSWORD or "")
DATABASE_URL = (
    f"mysql+asyncmy://{settings.LOCAL_MYSQL_USER}:{_password}"
    f"@{settings.LOCAL_MYSQL_HOST}:{settings.LOCAL_MYSQL_PORT}"
    f"/{settings.LOCAL_MYSQL_DB}?charset=utf8mb4"
)

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,   # 取连接前先探活 避免拿到已被mysql断开的连接
    pool_recycle=3600,    # 连接存活1小时后回收 规避mysql默认8小时超时
)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    """应用启动时调用 创建不存在的表（已存在表的新增列由 _ensure_columns 补齐）"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await _ensure_columns()


_TABLE_NEW_COLUMNS = {
    # 表名 -> {列名: (期望的列定义, 期望的 data_type)}
    # 注意: DDL 文本里不能出现百分号字面量
    # asyncmy 的 mogrify 用 `args is not None` 判断, 无参语句收到空元组仍会走 Python 的 % 格式化
    # 会抛 TypeError: not enough arguments for format string
    "video_audit_task": {
        "error_message": ("text null comment '异常信息 任务失败时写入'", "text"),
    },
    "score_rule_set": {
        "dimension": ("varchar(64) null comment '一级维度 填写后统一覆盖各评分项的维度'", "varchar"),
        "full_score": ("decimal(6,2) null comment '类目打分总分 用于校验评分项分值合计'", "decimal"),
    },
    "score_rule_item": {
        "remark": (
            "text null comment '备注 写入打分提示词作为该项补充判定说明'",
            "text",
        ),
        "oral_visual_weight": ("varchar(64) null comment '口述视觉权重 可留空 留空则符合评分标准即给满分 填写后写入打分提示词'", "varchar"),
        "oral_keywords": ("text null comment '口述关键词 写入打分提示词'", "text"),
        "image_refs": ("text null comment '操作图片 每行一个 OSS key 或 http 直链 作为规范参考图送模型'", "text"),
    },
}


async def _ensure_columns():
    """给已存在的规则表补新增列并纠正列类型 create_all 不会改动已建好的表"""
    if engine.dialect.name != "mysql":
        return
    async with engine.begin() as conn:
        for table, columns in _TABLE_NEW_COLUMNS.items():
            for column, (ddl, expected_type) in columns.items():
                existing = await conn.exec_driver_sql(
                    "select data_type from information_schema.columns "
                    "where table_schema = database() and table_name = %s and column_name = %s",
                    (table, column),
                )
                row = existing.first()
                if row is None:
                    await conn.exec_driver_sql(f"alter table {table} add column {column} {ddl}")
                    logger.info("%s 补列: %s", table, column)
                elif str(row[0]).lower() != expected_type:
                    await conn.exec_driver_sql(f"alter table {table} modify column {column} {ddl}")
                    logger.info("%s 列类型修正: %s -> %s", table, column, expected_type)


async def close_db():
    """应用关闭时调用 释放连接池"""
    await engine.dispose()


async def get_session() -> AsyncSession:
    """获取一个异步 session 用于依赖注入 异常时自动回滚"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


# =============== 业务查询函数 ===============

async def get_task(session: AsyncSession, task_id: int) -> VideoAuditTask | None:
    """根据 ID 查询任务 不存在返回 None"""
    result = await session.execute(
        select(VideoAuditTask).where(VideoAuditTask.id == task_id)
    )
    return result.scalar_one_or_none()


async def update_task_status(session: AsyncSession, task_id: int, status: int) -> None:
    """更新任务状态"""
    await session.execute(
        update(VideoAuditTask).where(VideoAuditTask.id == task_id).values(task_status=status)
    )
    await session.commit()


async def update_task_failure(session: AsyncSession, task_id: int, error_message: str) -> None:
    """更新任务状态为异常并记录错误信息"""
    await session.execute(
        update(VideoAuditTask)
        .where(VideoAuditTask.id == task_id)
        .values(task_status=3, error_message=error_message)
    )
    await session.commit()


async def clear_task_error(session: AsyncSession, task_id: int) -> None:
    """清空任务的异常信息"""
    await session.execute(
        update(VideoAuditTask)
        .where(VideoAuditTask.id == task_id)
        .values(error_message=None)
    )
    await session.commit()


async def save_audit_result(
    session: AsyncSession,
    task_id: int,
    score: float,
    result_json: dict,
    status: int | None = None,
) -> int:
    """保存打分结果到 result 表 可同时更新任务状态(同一事务 避免结果落库但状态卡在进行中) 返回 result_id"""
    result_obj = VideoAuditTaskResult(task_id=task_id, score=score, result_json=result_json)
    session.add(result_obj)
    if status is not None:
        await session.execute(
            update(VideoAuditTask).where(VideoAuditTask.id == task_id).values(task_status=status)
        )
    await session.commit()
    await session.refresh(result_obj)
    return result_obj.id


async def create_video_audit_task(session: AsyncSession, audit_type: str, oss_url: str) -> int:
    """创建审核任务 返回 task_id"""
    task = VideoAuditTask(audit_type=audit_type, oss_url=oss_url)
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return task.id


async def get_task_with_latest_result(session: AsyncSession, task_id: int):
    """查询任务及最新一条结果 找不到返回 None"""
    result = await session.execute(
        select(VideoAuditTask).where(VideoAuditTask.id == task_id)
    )
    task = result.scalar_one_or_none()
    if task is None:
        return None, None

    result = await session.execute(
        select(VideoAuditTaskResult)
        .where(VideoAuditTaskResult.task_id == task_id)
        .order_by(VideoAuditTaskResult.id.desc())
        .limit(1)
    )
    latest_result = result.scalar_one_or_none()
    return task, latest_result


async def list_video_audit_tasks(session: AsyncSession, page: int, page_size: int):
    """分页查询任务列表 按id倒序 返回(任务列表, 总条数)"""
    total = await session.scalar(select(func.count()).select_from(VideoAuditTask))
    result = await session.execute(
        select(VideoAuditTask)
        .order_by(VideoAuditTask.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    return result.scalars().all(), total or 0


async def get_orphan_task_ids(session: AsyncSession) -> list[int]:
    """查询所有卡在'进行中'(status=1) 的孤儿任务ID（服务崩溃遗留）"""
    result = await session.execute(
        select(VideoAuditTask.id).where(VideoAuditTask.task_status == 1)
    )
    return [row[0] for row in result.all()]


async def reset_task_status(session: AsyncSession, task_ids: list[int], from_status: int, to_status: int) -> int:
    """批量重置任务状态 返回受影响行数"""
    if not task_ids:
        return 0
    stmt = (
        update(VideoAuditTask)
        .where(VideoAuditTask.id.in_(task_ids), VideoAuditTask.task_status == from_status)
        .values(task_status=to_status)
    )
    result = await session.execute(stmt)
    await session.commit()
    return result.rowcount


# =============== 打分规则集 ===============

async def list_rule_sets(session: AsyncSession, audit_type: str | None = None) -> list[ScoreRuleSet]:
    """查询规则集列表 按审核类型、版本倒序"""
    stmt = select(ScoreRuleSet).order_by(ScoreRuleSet.audit_type, ScoreRuleSet.version.desc())
    if audit_type:
        stmt = stmt.where(ScoreRuleSet.audit_type == audit_type)
    return list((await session.execute(stmt)).scalars().all())


async def get_rule_set(session: AsyncSession, rule_set_id: int) -> ScoreRuleSet | None:
    """按 ID 查询规则集"""
    return await session.get(ScoreRuleSet, rule_set_id)


async def get_active_rule_set(session: AsyncSession, audit_type: str) -> ScoreRuleSet | None:
    """查询某个审核类型当前生效的规则集"""
    stmt = (
        select(ScoreRuleSet)
        .where(ScoreRuleSet.audit_type == audit_type, ScoreRuleSet.status == "active")
        .order_by(ScoreRuleSet.version.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def get_latest_draft(session: AsyncSession, audit_type: str) -> ScoreRuleSet | None:
    """查询某个审核类型最新的草稿规则集"""
    stmt = (
        select(ScoreRuleSet)
        .where(ScoreRuleSet.audit_type == audit_type, ScoreRuleSet.status == "draft")
        .order_by(ScoreRuleSet.version.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def get_rule_items(session: AsyncSession, rule_set_id: int) -> list[ScoreRuleItem]:
    """按顺序查询规则集下的结构化评分项"""
    stmt = (
        select(ScoreRuleItem)
        .where(ScoreRuleItem.rule_set_id == rule_set_id)
        .order_by(ScoreRuleItem.sort_order, ScoreRuleItem.id)
    )
    return list((await session.execute(stmt)).scalars().all())


async def count_rule_items(session: AsyncSession, rule_set_ids: list[int]) -> dict[int, int]:
    """批量统计各规则集的评分项数 返回 {rule_set_id: 项数} 无评分项的版本不出现在结果里"""
    if not rule_set_ids:
        return {}
    stmt = (
        select(ScoreRuleItem.rule_set_id, func.count(ScoreRuleItem.id))
        .where(ScoreRuleItem.rule_set_id.in_(rule_set_ids))
        .group_by(ScoreRuleItem.rule_set_id)
    )
    return {row[0]: int(row[1]) for row in (await session.execute(stmt)).all()}


async def create_rule_draft(
    session: AsyncSession,
    audit_type: str,
    kind: str,
    source: str,
    content: str | None = None,
    remark: str | None = None,
    operator: str | None = None,
) -> ScoreRuleSet:
    """新建草稿规则集 版本号取该类型当前最大版 +1"""
    max_version = await session.scalar(
        select(func.max(ScoreRuleSet.version)).where(ScoreRuleSet.audit_type == audit_type)
    )
    rule_set = ScoreRuleSet(
        audit_type=audit_type,
        version=int(max_version or 0) + 1,
        kind=kind,
        status="draft",
        source=source,
        content=content,
        remark=remark,
        operator=operator,
    )
    session.add(rule_set)
    await session.commit()
    await session.refresh(rule_set)
    return rule_set


async def save_rule_draft(
    session: AsyncSession,
    rule_set: ScoreRuleSet,
    rows: list[dict],
    content: str | None = None,
    remark: str | None = None,
    operator: str | None = None,
) -> None:
    """全量覆盖保存草稿: 评分项先删后插 保证顺序与页面一致

    规则集上的维度/类目打分总分由调用方直接赋在 rule_set 上 随本次 commit 一起落库
    """
    rule_set.remark = remark or rule_set.remark
    rule_set.operator = operator or rule_set.operator
    if content is not None:
        rule_set.content = content
    await session.execute(delete(ScoreRuleItem).where(ScoreRuleItem.rule_set_id == rule_set.id))
    for order, row in enumerate(rows):
        session.add(ScoreRuleItem(rule_set_id=rule_set.id, sort_order=order, **row))
    await session.commit()


async def publish_rule_set(session: AsyncSession, rule_set: ScoreRuleSet) -> None:
    """发布规则集: 同类型其他生效版置为归档 本版置为生效"""
    await session.execute(
        update(ScoreRuleSet)
        .where(ScoreRuleSet.audit_type == rule_set.audit_type, ScoreRuleSet.status == "active")
        .values(status="archived", update_time=datetime.now())
    )
    rule_set.status = "active"
    rule_set.published_at = datetime.now()
    await session.commit()


async def delete_rule_draft(session: AsyncSession, rule_set: ScoreRuleSet) -> None:
    """删除草稿规则集及其评分项"""
    await session.execute(delete(ScoreRuleItem).where(ScoreRuleItem.rule_set_id == rule_set.id))
    await session.delete(rule_set)
    await session.commit()
