"""共用的例外類別。"""


class UserError(RuntimeError):
    """可以直接顯示給使用者看的錯誤（不是程式 bug），例如私人影片、直播中。"""


class Cancelled(BaseException):
    """使用者按了取消。繼承 BaseException（同 KeyboardInterrupt），
    才不會被各處的 except Exception 當成一般錯誤吞掉。"""
